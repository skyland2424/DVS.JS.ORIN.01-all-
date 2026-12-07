#!/usr/bin/env python3
"""Build the timing model against pinned Ramulator 2.1 and generate publication schedules."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RAMULATOR_COMMIT = "7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da"
FROZEN_CYCLES = {8: 38361, 4: 27569}
FRONTEND_SOURCES = [
    "base/config.cpp",
    "dram/device.cpp",
    "dram/node.cpp",
    "dram/dram_spec.cpp",
    "dram/impl/LPDDR5.cpp",
]


def build(repo, build_dir, scratch):
    revision = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != RAMULATOR_COMMIT:
        raise SystemExit(f"Ramulator revision {revision} differs from required {RAMULATOR_COMMIT}")

    yaml_library = build_dir / "_deps/yaml-cpp-build/libyaml-cpp.a"
    if not yaml_library.is_file():
        subprocess.run([
            "cmake", "-S", repo, "-B", build_dir,
            "-DRAMULATOR_PYTHON_BINDINGS=OFF", "-DCMAKE_BUILD_TYPE=Release",
        ], check=True)
        subprocess.run(["cmake", "--build", build_dir, "--target", "yaml-cpp", "-j2"], check=True)

    # Generate the upstream timing/organization tables from the same revision
    # used by the C++ command checker.
    config = scratch / "device.json"
    env = dict(os.environ, PYTHONPATH=str(repo / "python"))
    preset = ("import json; from ramulator.dram import LPDDR5; "
              "device=LPDDR5(org_preset='LPDDR5_8Gb_x16', timing_preset='LPDDR5_6400'); "
              "print(json.dumps({'dram':device.to_config()}))")
    with config.open("w") as out:
        subprocess.run([sys.executable, "-c", preset], env=env, stdout=out, check=True)

    binary = scratch / "row_controller"
    sources = [repo / "src/ramulator" / name for name in FRONTEND_SOURCES]
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O2", "-std=c++20", "-I", repo / "src",
        "-I", repo / "ext/yaml-cpp/include", HERE / "row_controller.cpp",
        *sources, yaml_library, "-o", binary,
    ], check=True)
    return binary, config


def run(binary, config, bits, policy, pack=8, anchor=0):
    cmd = [binary, config, str(bits), policy, str(pack), str(anchor)]
    log = subprocess.run(cmd, text=True, capture_output=True)
    if log.returncode:
        raise RuntimeError(f"Controller failed for {bits}-bit {policy}: {log.stderr}")
    timing = json.loads(log.stdout)
    events = {name: [] for name in ("row", "output", "wave", "hidden_max", "scale")}
    for line in log.stderr.splitlines():
        name, *values = line.split()
        events[name].append(list(map(int, values)))
    rows = events["row"]
    output = events["output"]
    scale, = events["scale"][0]
    if [r[0] for r in rows] != list(range(2048)) or [r[0] for r in output] != list(range(2048 // pack + 1)):
        raise ValueError("Expected each row, result transaction and scale exactly once")
    row_cycles = [r[1] for r in rows]
    if row_cycles[0] < 0 or any(a >= b for a, b in zip(row_cycles, row_cycles[1:])):
        raise ValueError("Invalid arithmetic readiness order")
    for index, eligible, issued, completed in output:
        dependency = row_cycles[(index + 1) * pack - 1] if index < 2048 // pack else scale
        if not dependency <= eligible <= issued < completed <= timing["cycles"]:
            raise ValueError(f"Invalid output dependency at transaction {index}")
        if policy in ("frozen", "bulk") and issued < row_cycles[-1]:
            raise ValueError("Held output reached memory before all rows were ready")
    return dict(timing=timing, rows=row_cycles, out=output, waves=events["wave"], scale=scale)


def ns(cycles):
    # 1.25 ns per clock. Round upwards to prevent premature GPU-proxy release.
    return (5 * cycles + 3) // 4


def schedule(run, masked=False):
    key = "word" if masked else "burst"
    output = run["out"]
    result = dict(row_ready_ns=list(map(ns, run["rows"])))
    result[f"{key}_release_ns"] = [ns(row[2]) for row in output[:-1]]
    result[f"{key}_visible_ns"] = [ns(row[3]) for row in output[:-1]]
    result["scale_ready_ns"] = ns(run["scale"])
    result["scale_release_ns"] = ns(output[-1][2])
    if masked:
        result["scale_visible_ns"] = ns(output[-1][3])
    result["completion_ns"] = ns(run["timing"]["cycles"])
    return result


def metadata(run):
    timing = run["timing"]
    return dict(
        cycles=timing["cycles"], device_us=timing["cycles"] * .00125,
        wave_gather_exit_and_scheduled_fabric_start_ck=run["waves"],
        first_row_ready_us=run["rows"][0] * .00125,
        last_row_ready_us=run["rows"][-1] * .00125, return_payload_bytes=8196,
        physical_return_write_bytes=len(run["out"]) * 32,
        first_write_complete_us=min(t[3] for t in run["out"]) * .00125,
        last_write_complete_us=max(t[3] for t in run["out"]) * .00125,
        commands=timing["commands"], phases_ck=timing["critical_channel_phases_ck"],
    )


def generate(binary, config):
    schedules, frozen, masked, results = {}, {}, {}, {}
    for bits in (8, 4):
        reference = run(binary, config, bits, "frozen")
        if reference["timing"]["cycles"] != FROZEN_CYCLES[bits]:
            raise ValueError(f"Frozen {bits}-bit controller calibration changed")
        free_early = run(binary, config, bits, "early")
        free_bulk = run(binary, config, bits, "bulk")
        # Hold arithmetic readiness fixed when isolating the output policy.
        anchor = max(free_early["waves"][1][1], free_bulk["waves"][1][1])
        early = run(binary, config, bits, "early", anchor=anchor)
        bulk = run(binary, config, bits, "bulk", anchor=anchor)
        literal = run(binary, config, bits, "early", pack=1)
        if early["rows"] != bulk["rows"] or early["scale"] != bulk["scale"]:
            raise ValueError("Paired policies have different computation deadlines")
        for variant, extra_writes in ((early, 0), (bulk, 0), (literal, 1792)):
            counts = variant["timing"]["commands"]
            base = reference["timing"]["commands"]
            for key in ("PBMAC_bank_bursts", "PBGATHER_bank_bursts", "PBSTORE_bank_bursts", "RD"):
                if counts[key] != base[key]:
                    raise ValueError(f"Unexpected command count for {key}")
            if counts["WR"] != base["WR"] + extra_writes:
                raise ValueError("Unexpected output traffic")
        schedules[bits] = schedule(early)
        for key, value in schedule(bulk).items():
            if key != "row_ready_ns":
                schedules[bits]["bulk_" + key] = value
        frozen[bits] = schedule(reference)
        masked[bits] = schedule(literal, masked=True)
        results[bits] = dict(
            early=metadata(early), bulk=metadata(bulk), original_frozen=metadata(reference),
            masked_one_word_per_write=metadata(literal), unconstrained_early=metadata(free_early),
            unconstrained_bulk=metadata(free_bulk), common_second_wave_fabric_start_ck=anchor,
            matched_bulk_minus_early_us=.00125 * (bulk["timing"]["cycles"] - early["timing"]["cycles"]),
            unconstrained_bulk_minus_early_us=.00125 * (free_bulk["timing"]["cycles"] - free_early["timing"]["cycles"]),
        )
    return {"schedule": schedules, "frozen_schedule": frozen, "masked_schedule": masked, "results": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ramulator", type=Path, required=True, help="Pinned Ramulator 2.1 Git checkout")
    p.add_argument("--output", type=Path, required=True, help="Directory for generated JSON files")
    p.add_argument("--build-dir", type=Path, help="Reusable CMake build directory for Ramulator dependencies")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        binary, config = build(args.ramulator.resolve(), (args.build_dir or scratch / "build").resolve(), scratch)
        outputs = generate(binary, config)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        (args.output / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    for bits, record in outputs["results"].items():
        print(f"INT{bits} early {record['early']['device_us']:.3f} us, "
              f"held {record['bulk']['device_us']:.3f} us, "
              f"masked {record['masked_one_word_per_write']['device_us']:.3f} us")


if __name__ == "__main__":
    main()

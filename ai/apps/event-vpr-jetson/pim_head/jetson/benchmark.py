"""Measure GPU-resident input to GPU-resident descriptor with modeled row readiness on Jetson Orin."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
FROZEN_QUERIES = "q0000 q0008 q0017 q0026 q0035 q0044 q0052 q0062 q0071 q0080 q0090 q0099".split()
# Device method, prearm flag, explicit cache ownership flag.
METHODS = {
    "literal_row": (0, 1, 1), "streamed_burst": (1, 1, 1), "held_burst": (2, 1, 1),
    "streamed_coherent": (1, 1, 0), "streamed_launch": (1, 0, 1), "frozen_bulk": (3, 1, 1),
    "masked_row": (5, 1, 1),
}
PRIMARY_ARMS = ["gpu", "literal_row", "streamed_burst", "held_burst",
                "streamed_coherent", "streamed_launch", "frozen_bulk"]


def build(tmp, cuda):
    nvcc = cuda / "bin/nvcc"
    objs = []
    for source in ("native", "device"):
        obj = tmp / (source + ".o")
        args = [str(nvcc), "-std=c++17", "-arch=sm_87", "-O3", "-Xcompiler=-fPIC"]
        if source == "native":
            args.append("--fmad=false")
        subprocess.run([*args, "-c", str(HERE / (source + ".cu")), "-o", str(obj)], check=True)
        objs.append(str(obj))
    lib = tmp / "row_publish.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off",
                    "-march=armv8.2-a+fp16", "-I" + str(cuda / "include"), str(HERE / "endpoint.cpp"), *objs,
                    "-L" + str(cuda / "lib64"), "-Wl,-rpath," + str(cuda / "lib64"), "-lcudart", "-o", str(lib)], check=True)
    api = ct.CDLL(str(lib))
    p, i = ct.c_void_p, ct.c_int
    declarations = [
        ("configure_endpoint", [p,i], None), ("configure_gpu_control", [p]*6, None),
        ("setup_nibbles", [p]*6, None), ("timed_gpu_control", [i], ct.c_double),
        ("timed_nibbles", [i], ct.c_double), ("read_return", [p], None),
        ("prime_head", [i,i], None), ("controller_setup", [i]+[p]*6, i),
        ("row_setup", [i,p,p], None), ("row_plan", [i,i,p,i], None),
        ("row_prep", [i,i,i], None), ("row_head", [i,i,i,i,p,p,p], ct.c_double),
        ("reply_ptr", [], p), ("codes_ptr", [], p), ("row_finish", [], None),
        ("row_trace", [p], None), ("on_device_ns", [], ct.c_uint64),
        ("controller_finish", [], None), ("finish_nibbles", [], None), ("finish_endpoint", [], None),
    ]
    for name, args, result in declarations:
        fn = getattr(api, name)
        fn.argtypes, fn.restype = args, result
    return api


def validated_fixture(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: np.ascontiguousarray(archive[k]) for k in archive.files}
    ids = data["ids"]
    if ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid ids in fixture")
    n = len(ids)
    expected = {"pooled": ("f4",(n,2048)), "bias1": ("f4",(1638,)), "bias2": ("f4",(2048,))}
    for b in (8,4):
        schema = {
            "request": ("u1",(n,2048*b//8)), "input_scale": ("f4",(n,)),
            "lanes": ("i4",(n,2048,8)), "return_words": ("u4",(n,2049)),
            "weight1": ("u1",(1638,2048*b//8)), "weight_scale1": ("f4",(1638,)),
            "weight2": ("u1",(2048,1664*b//8)), "weight_scale2": ("f4",(2048,)),
            "gpu_descriptor": ("f4",(n,2048)), "cpu_descriptor": ("f4",(n,2048)),
        }
        expected.update({f"int{b}_{key}": value for key,value in schema.items()})
    for key, (dtype, shape) in expected.items():
        arr = data[key]
        if arr.dtype != dtype or arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"Invalid fixture field {key}: got {arr.shape} {arr.dtype}, expected {shape} {dtype}")
    return data


def schedule_plans(folder, bits, masked):
    def read(file):
        return json.loads((folder / file).read_text())[str(bits)]
    def plan(entry, gate, prefix=""):
        ready = np.asarray(entry["row_ready_ns"])
        issue = np.asarray(entry[gate])
        if issue.shape == (256,):
            issue = np.repeat(issue, 8)
        finish = entry[prefix + "completion_ns"]
        scale = entry[prefix + "scale_release_ns"]
        if (ready.shape != (2048,) or issue.shape != ready.shape or not np.isfinite(ready).all()
                or not np.isfinite(issue).all() or np.any(ready < 0)
                or np.any(issue < ready) or np.any(issue > finish) or not 0 <= scale <= finish <= 2**32-1):
            raise ValueError("Invalid causal timing schedule")
        return np.ascontiguousarray(np.ceil(np.r_[ready,issue,finish,scale]),dtype=np.uint32)
    entry = read("schedule.json")
    if np.min(entry["bulk_burst_release_ns"]) < max(entry["row_ready_ns"]):
        raise ValueError("Held publication began before the last row")
    result = {0:plan(entry,"row_ready_ns"), 1:plan(entry,"burst_release_ns"),
              2:plan(entry,"bulk_burst_release_ns","bulk_")}
    if masked:
        result[5] = plan(read("masked_schedule.json"),"word_release_ns")
    else:
        result[3] = plan(read("frozen_schedule.json"),"burst_release_ns")
    return result


def run(api, data, schedules, args):
    ids = data["ids"].tolist()
    chosen = args.queries or (FROZEN_QUERIES if set(FROZEN_QUERIES).issubset(ids) else ids)
    if len(set(chosen)) != len(chosen) or not set(chosen).issubset(ids):
        raise ValueError("Query IDs must be unique members of the supplied fixture")
    indices = [ids.index(q) for q in chosen]
    api.configure_endpoint(data["pooled"].ctypes.data,len(ids))
    for bits, fn in [(8,api.configure_gpu_control),(4,api.setup_nibbles)]:
        keys = [f"int{bits}_weight1", f"int{bits}_weight_scale1", "bias1",
                f"int{bits}_weight2", f"int{bits}_weight_scale2", "bias2"]
        fn(*[data[k].ctypes.data for k in keys])
    exchange = [data[f"int{b}_{k}"].ctypes.data for b in (8,4) for k in ("return_words","request","input_scale")]
    api.controller_setup(len(ids),*exchange)
    api.row_setup(len(ids),*[data[f"int{b}_lanes"].ctypes.data for b in (8,4)])
    arms = ["gpu","masked_row","streamed_burst","held_burst"] if args.masked else PRIMARY_ARMS
    by_width = {b:schedule_plans(schedules,b,args.masked) for b in (8,4)}
    for b, plans in by_width.items():
        for mode, plan in plans.items():
            api.row_plan(b,mode,plan.ctypes.data,int(args.trace))
    reply = np.ctypeslib.as_array((ct.c_uint32*2049).from_address(api.reply_ptr()))
    packed = np.ctypeslib.as_array((ct.c_uint8*2048).from_address(api.codes_ptr()))
    out = np.empty(2048,np.float32)
    native = {8:api.timed_gpu_control,4:api.timed_nibbles}

    diagnostics = []
    def call(q,b,arm,record=False):
        prefix = f"int{b}_"
        if arm == "gpu":
            t = native[b](q)
            expected = data[prefix+"gpu_descriptor"][q]
        else:
            mode, prearm, maintain = METHODS[arm]
            api.row_prep(b,mode,prearm)
            trace = np.zeros(3,np.float64) if record and args.trace else None
            t = api.row_head(q,b,prearm,maintain,data[prefix+"weight_scale2"].ctypes.data,data["bias2"].ctypes.data,
                             trace.ctypes.data if trace is not None else None)
            np.testing.assert_array_equal(reply,data[prefix+"return_words"][q])
            np.testing.assert_array_equal(packed[:2048*b//8],data[prefix+"request"][q])
            expected = data[prefix+"cpu_descriptor"][q]
            if trace is not None:
                raw = np.empty(4105,np.uint32)
                api.row_trace(raw.ctypes.data)
                ready, issued = raw[:2048],raw[2048:4096]
                gates = by_width[b][mode]
                assert (ready>=gates[:2048]).all() and (issued>=gates[2048:4096]).all()
                assert (issued>=ready).all() and raw[-1]>=gates[-1]
                done = api.on_device_ns()
                assert done >= max(gates[-2],raw[4096:4104].max(),issued.max())
                diagnostics.append(dict(query=ids[q],bits=b,arm=arm,completed_ns=done,
                    rows_issued_before_last_ready=int(np.sum(issued<gates[:2048].max())),
                    voluntary_switches=int(trace[2])))
        api.read_return(out.ctypes.data)
        np.testing.assert_array_equal(out,expected)
        return t

    rng = np.random.default_rng(args.seed)
    records = []
    try:
        for bits in (8,4):
            for q in rng.permutation(len(ids)):
                for arm in arms:
                    call(int(q),bits,arm)
        tests = [(b,arm) for b in (8,4) for arm in arms]
        for rep in range(-2,args.reps):
            for q in rng.permutation(indices):
                for j in rng.permutation(len(tests)):
                    b,arm = tests[j]
                    api.prime_head(int(q),24)
                    t = call(int(q),b,arm,record=rep>=0)
                    if rep >= 0:
                        records.append([rep,ids[q],b,arm,t])
    finally:
        api.row_finish()
        api.controller_finish()
        api.finish_nibbles()
        api.finish_endpoint()
    return dict(units="microseconds", fields=["repeat","query","bits","arm","wall_us"],
                checked_inputs=len(ids), timed_queries=chosen, reps=args.reps, seed=args.seed,
                instrumented=args.trace, traces=diagnostics, rows=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", required=True, type=Path, help="NPZ produced by prepare.py")
    p.add_argument("--schedules", required=True, type=Path, help="Directory produced by model/generate.py")
    p.add_argument("--output", required=True, type=Path, help="New output JSON")
    p.add_argument("--queries", nargs="+", help="Specific query IDs (default uses frozen 12 if present)")
    p.add_argument("--reps", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026120767)
    p.add_argument("--masked", action="store_true",help="Time the separately masked-write schedule")
    p.add_argument("--trace", action="store_true",help="Run separate instrumented row-readiness and store-issue checks")
    p.add_argument("--cuda-home",type=Path,help="CUDA toolkit directory (otherwise CUDA_HOME or nvcc on PATH)")
    args=p.parse_args()
    if args.reps < 1:
        p.error("reps must be positive")
    if args.output.exists():
        p.error("output already exists")
    nvcc = shutil.which("nvcc")
    cuda = args.cuda_home or (Path(os.environ["CUDA_HOME"]) if "CUDA_HOME" in os.environ
                              else Path(nvcc).resolve().parents[1] if nvcc else Path("/usr/local/cuda"))
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    data=validated_fixture(args.fixture)
    with tempfile.TemporaryDirectory() as tmp:
        result=run(build(Path(tmp),cuda),data,args.schedules,args)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(f"Verified {result['checked_inputs']} inputs; wrote {len(result['rows'])} timings.")


if __name__=="__main__":
    main()

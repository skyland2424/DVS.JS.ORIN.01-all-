"""Validate the archived paired trials and print the head-latency comparisons."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
COLUMNS = ["experiment", "session", "repeat", "query_id", "precision_bits", "arm", "elapsed_us"]


def load_trials(path, protocol):
    sessions = protocol["sessions"]
    queries = protocol["timed_query_ids"]
    widths = protocol["precisions_bits"]
    pairs = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"unexpected CSV header {reader.fieldnames!r}")
        for line, row in enumerate(reader, start=2):
            experiment, session = row["experiment"], row["session"]
            spec = sessions.get(experiment, {}).get(session)
            repeat, bits = int(row["repeat"]), int(row["precision_bits"])
            query, arm, elapsed = row["query_id"], row["arm"], float(row["elapsed_us"])
            if (None in row or spec is None or query not in queries or bits not in widths
                    or repeat not in range(spec["repetitions"]) or arm not in spec["arms"]
                    or not math.isfinite(elapsed) or elapsed <= 0):
                raise ValueError(f"unexpected trial at CSV line {line}")
            key = (experiment, session, bits, repeat, query)
            trial = pairs.setdefault(key, {})
            if arm in trial:
                raise ValueError(f"duplicate {arm} measurement for {key}")
            trial[arm] = elapsed
    for experiment, entries in sessions.items():
        for session, spec in entries.items():
            required = set(spec["arms"])
            for bits in widths:
                for repeat in range(spec["repetitions"]):
                    for query in queries:
                        key = (experiment, session, bits, repeat, query)
                        missing = required.difference(pairs.get(key, {}))
                        if missing:
                            raise ValueError(f"missing {', '.join(sorted(missing))} for {key}")
    return pairs


def show_table(title, pairs, protocol, experiment, sessions, arms, control="gpu"):
    print(f"## {title}\n")
    print("| Session | Precision | Candidate | Pairs | Candidate µs | Control µs | Control minus candidate µs |")
    print("|---|---|---|---:|---:|---:|---:|")
    for session in sessions:
        spec = protocol["sessions"][experiment][session]
        for bits in protocol["precisions_bits"]:
            values = [pairs[experiment, session, bits, repeat, query]
                      for repeat in range(spec["repetitions"]) for query in protocol["timed_query_ids"]]
            for arm, display in arms:
                candidate = mean(v[arm] for v in values)
                baseline = mean(v[control] for v in values)
                margin = mean(v[control] - v[arm] for v in values)
                print(f"| {session} | INT{bits} | {display} | {len(values)} | {candidate:.2f} | {baseline:.2f} | {margin:+.2f} |")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "paired_timings.csv")
    args = parser.parse_args()
    protocol = json.loads((HERE / "protocol.json").read_text())
    try:
        pairs = load_trials(args.csv, protocol)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Invalid timing data: {error}\n")
    both = ("first", "repeat")
    print("Positive margins mean the candidate finished sooner than its matched control.\n")
    show_table("Timer-modeled controller versus native GPU", pairs, protocol, "timer_chaining", both,
               [("pipelined_divider", "One completion"), ("two_wakes", "Two completions")])
    show_table("Completion and cache handling versus native GPU", pairs, protocol, "device_completion", both,
               [("timer_ownership/nominal", "Timer and cache maintenance"),
                ("standby_ownership/nominal", "Prearmed device and cache maintenance"),
                ("mapped_dirty/nominal", "Per-head graph launch and coherent return")])
    show_table("Ready-row writes versus native GPU", pairs, protocol, "row_publication", both,
               [("literal_row", "Write each row"), ("streamed_burst", "Combine eight ready rows"),
                ("held_burst", "Hold all rows")])
    show_table("Ready-row writes versus holding identical ready rows", pairs, protocol, "row_publication", both,
               [("streamed_burst", "Combine eight ready rows")], control="held_burst")
    show_table("Individually masked writes versus native GPU", pairs, protocol, "row_publication", ("masked_writes",),
               [("masked_row", "One masked memory transaction per row")])


if __name__ == "__main__":
    main()

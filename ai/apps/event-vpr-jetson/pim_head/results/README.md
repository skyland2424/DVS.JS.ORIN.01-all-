# Paired Jetson head measurements

Run the following from this directory with any recent Python 3 installation. The analysis uses the standard library and prints Markdown tables.

```sh
python3 summarize.py
```

[paired_timings.csv](paired_timings.csv) contains individual, uninstrumented whole-head latencies in microseconds for the selected experimental arms. Pairing uses the experiment, session, precision, repetition and query ID. The rows preserve execution order within each session. [protocol.json](protocol.json) lists the expected queries, arms and repetitions independently of the CSV, so missing full trials, missing individual arms and duplicate measurements fail validation. All timed sessions used 12 frozen Brisbane queries and 24 untimed INT8 GPU head calls to warm each timed arm. Treat repeated timings of one query as repeated observations of the same input.

## Experiments

- **Timer-modeled chaining** uses a blocking timer to represent modeled device service. Both chained projections return 2,048 final INT32 sums and a hidden FP32 scale. The `two_wakes` control publishes and consumes the full lane partials at each projection. The one-completion arms use wide, nominal and narrow controller configurations with distinct simulated service times.
- **Device completion** replaces the timer and preloaded result with a Jetson GPU proxy for device publication. A prearmed producer waits for the request, writes the result to mapped memory and signals the sleeping CPU. `standby_ownership` includes explicit cache maintenance. The producer launch is outside the timed interval. `mapped_dirty` includes a graph launch per head and a coherent mapped return. `standby_dirty` is the prearmed coherent control, and `standby_ack` uses an acknowledgment with preloaded results. `standby_inclusive_ownership` is an optimistic overlap sensitivity using precomputed result data. Timer controls allow comparison with software wakeup and preloaded or copied results. The suffix identifies the controller service setting. The nominal fabric moves 32 bytes per 800 MHz clock and the divider can accept a new value every four clocks.
- **Row publication** keeps that nominal configuration. The producer reduces eight real signed INT32 partials per row after its modeled eligibility time. `literal_row` issues ordinary 4-byte stores as the rows become ready. `streamed_burst` releases eight adjacent sums at the modeled 32-byte write deadline, while `held_burst` returns the same sums with equal arithmetic readiness after the last row. Each uses one blocking completion and explicit cache maintenance. `frozen_bulk` retains the earlier all-layer phase ordering. `streamed_coherent` uses the coherent mapped buffer, and `streamed_launch` additionally charges a per-head graph launch with explicit maintenance. The separate `masked_writes` session gates individual stores at the modeled deadlines for distinct masked 32-byte transactions. Actual GPU memory transactions can coalesce.

The native GPU control appears as `gpu` in each session and precision. Timings include the boundary from GPU-resident pooled input to GPU-resident normalized descriptor. The CPU performs the final scaling, bias, residual and normalization on the offload path. The Jetson supplies the measured GPU and host costs. The LPDDR5-PIM controller is hypothetical. Per-row timestamps record store issue on the Jetson. The final event precedes the CPU check of the complete result buffer.

## Model and quality evidence

[validation_and_model.json](validation_and_model.json) contains the initial 60.6 µs INT8 headroom estimate, the controller service assumptions, modeled row-return traffic and timing, cache microbenchmark means, traced row-store counters, exact same-precision checks and the frozen Brisbane shortlist retrieval results. The functional checks compare the chain to the accepted integer baseline of each precision. The retrieval section separately compares first predictions with the FP32 head. The aggregate quality counts cover 98 queries and 311 references with a 70 m positive radius. The hardware rerun uses separately obtained pooled inputs and model weights.

[brisbane_windows.csv](brisbane_windows.csv) lists the 409 window IDs in pooled-feature order. Start and end are integer ROS event timestamps in microseconds, with the end exclusive. The windows come from the [public Brisbane-Event-VPR dataset](https://huggingface.co/datasets/TobiasRobotics/brisbane-event-vpr).

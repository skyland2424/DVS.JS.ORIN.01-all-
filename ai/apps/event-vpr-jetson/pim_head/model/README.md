# Chained projection timing model

This original command scheduler models a proposed controller executing the EventGeM head on an eight-channel LPDDR5-6400 memory system. It uses the public Ramulator 2.1 LPDDR5 command checker and timing preset. Eight participating banks per internal command, a four-clock command interval, a 150 ns per-tile fence, 32 aggregate fabric bytes per clock and an FP32 division initiation interval of four clocks are design assumptions. The clock period is 1.25 ns. The external data command interval is calibrated to the Jetson's measured 65.16 GB/s sequential-read rate. Device timings exclude CPU scheduling, cache ownership and notification costs. [Ramulator source revision](https://github.com/CMU-SAFARI/ramulator2/tree/7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da)

## Generate the schedules

Use Python 3, PyYAML, Git, CMake and a C++20 compiler. From this directory, obtain the pinned external dependency and run the generator. CMake fetches its upstream build dependencies into the Ramulator checkout on the first build. The model requires no camera, GPU, PyTorch, pretrained weights or recorded events.

```sh
git clone https://github.com/CMU-SAFARI/ramulator2.git /tmp/ramulator2-row-study
git -C /tmp/ramulator2-row-study checkout 7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da
python3 generate.py --ramulator /tmp/ramulator2-row-study --build-dir /tmp/ramulator-row-build --output /tmp/row-schedules
```

## Outputs

| File | Contents |
|---|---|
| `schedule.json` | INT8 and INT4 arithmetic-ready times for all 2,048 final rows, 32-byte write issue and completion times, hidden-scale timing and a single terminal completion. Fields prefixed `bulk_` hold all rows for a matched comparison. Both policies share the same per-row arithmetic deadlines. |
| `masked_schedule.json` | Per-row write times when each four-byte sum occupies a separate masked 32-byte transaction. |
| `frozen_schedule.json` | Original controller schedule that finishes both waves before gathering and reducing the final lane sums. |
| `results.json` | Clock counts, traffic, modeled device time, unconstrained and matched comparisons, and assertions checked by the generator. |

Trace deadlines use whole nanoseconds rounded upward. Eight adjacent INT32 sums fill one 32-byte write. The last four-byte FP32 scale occupies a separate transaction. For the strict masked-write case, each sum consumes its own transaction and the controller assumes byte masks. The threshold for CPU buffer consumption is the terminal completion after all writes.

At the fixed configuration, matched streaming and held service times are 46.00000 and 46.13625 µs at INT8, and 32.34875 and 32.48125 µs at INT4. These are simulated device intervals. The host benchmark measures publication, completion and the remaining head operations on the Jetson.

# Can processing in memory speed up the EventGeM projection head?

The final two EventGeM projections map 2,048 pooled features through 1,638 hidden values back to a 2,048-element descriptor. We compared moving those projections to a hypothetical LPDDR5 processing-in-memory (PIM) controller with running the same quantized head on the Jetson Orin Nano GPU. INT8 preserved all 98 of the FP32 shortlist-verified first matches. INT4 preserved Recall@1 (58/98) and changed four first matches, all on queries already missed by FP32.

**The GPU remains the measured baseline.** The initial INT8 model left 60.6 µs for additional overhead. Chaining both projections reduced CPU-visible results from 118,784 to 8,196 bytes and allowed one completion per head. When we included real device publication, a blocking wakeup and explicit cache maintenance, the nominal INT8 advantage changed sign across sessions and INT4 lost in both. Publishing rows as they became ready saved less than 1 µs over holding them until the end. These findings concern the projection head. The existing camera collection and full-precision encoder are separate.

## What changed as the measurement became more complete?

| Test of the chained head | INT8 GPU time minus candidate, two runs | INT4 GPU time minus candidate, two runs |
|---|---:|---:|
| One timer represents device completion, CPU copies the result | +25.90 / +29.15 µs | +12.95 / +11.66 µs |
| Waiting device publishes and signals, CPU explicitly maintains caches | +0.50 / −4.49 µs | −12.84 / −17.89 µs |
| Waiting device sums final lanes and streams eight ready rows per write, one final signal | −3.96 / +3.07 µs | −14.93 / −11.61 µs |

Positive values favor the PIM candidate. Each row uses the native GPU control measured in its own two sessions. For the final experiment the INT8 native GPU took 171.06 and 175.17 µs, compared with 175.03 and 172.09 µs for streaming. At INT4 the GPU took 144.29 and 147.37 µs, compared with 159.22 and 158.98 µs. An immediate 4-byte store per row also lost on mean latency at both precisions. The paired trials and their inputs to the analysis are available under [results](results/README.md).

## What ran on hardware?

The stock module has ordinary LPDDR5. We modeled eight productive banks per command, resident weights, a 32-byte-per-clock aggregate gather fabric, and a divider accepting one independent FP32 value every four clocks at 800 MHz. Our research controller reduces the bank lanes, rescales, adds bias, applies ReLU, computes the maximum across the hidden vector, rounds and packs it for the second projection. The CPU receives 2,048 INT32 row sums plus the hidden activation scale and finishes the residual and normalization. Samsung’s public HBM work and LPDDR5X-PIM paper describe the architectural starting points. The chained controller and its timings are study assumptions. [Samsung HBM-PIM paper](https://doi.org/10.1109/ISCA52012.2021.00013) · [Public LPDDR5X-PIM paper](https://arxiv.org/abs/2606.00636)

On the Jetson, native GPU execution, result stores, CPU wakeup, cache maintenance, final arithmetic and GPU input/output transfers were measured. In the streaming test a GPU producer already waiting for a request computed each final sum from eight real INT32 lanes after the modeled ready time. One completion followed the final system fence. The producer was armed before timing. The warmed comparisons used 12 real queries from the frozen Brisbane set of 311 references and 98 queries. All 409 inputs passed payload and descriptor checks at each precision. Hardware area, energy and the interrupt path of a physical PIM controller remain open.

![Measured store issue times for INT8 and INT4](figures/observed_writes.png)

The blue curve shows stores issued as eight adjacent sums became ready. The orange dashed curve shows stores held for the last row. Each curve shows the median time to issue that many stores across 144 traced calls per precision. Whole-head timings came from separate, uninstrumented trials. [Figure data](figures/row_store_timeline.csv)

## Reproduce the study

- **Analyze the recorded Jetson trials** on a laptop with Python’s standard library. [Paired timings and analysis](results/README.md)
- **Check the controller arithmetic** on a little-endian Linux machine with NumPy and a C++17 compiler. Run `python3 functional/check.py` from this directory. The deterministic check verifies hidden codes, scale and all 2,048 row sums at both precisions against independent integer matrix products. [Functional controller](functional/controller.cpp)
- **Regenerate the LPDDR5 schedules** using the project’s timing model and the pinned public Ramulator dependency. [Model and build instructions](model/README.md)
- **Run the matched hardware benchmark** on a compatible Jetson using separately obtained EventGeM weights and pooled features. [Jetson commands and input formats](jetson/README.md)

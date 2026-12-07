# Event-based visual place recognition on Jetson Orin

This project evaluates EventGeM inference on Jetson Orin. A strict FP32 Triton attention kernel replaces the explicit attention operation. An optional front end builds the same ten-channel event representation directly from decoded event groups. A separate [study of the global descriptor’s residual MLP after regional GeM pooling](pim_head/README.md) compares the Jetson GPU with a modeled LPDDR5 processing-in-memory controller.

## Repository guide

| Location | Contents |
|---|---|
| `scripts/` | Brisbane route selection, post-head descriptor validation, retrieval evaluation, geometric verification and search benchmarks |
| `attention_bench/` | Attention implementations, timing harness and numerical validation |
| [pim_head/](pim_head/README.md) | INT8 and INT4 projection-head experiments, matched Jetson measurements and public controller model |
| `nrv/adapter/` | Decoded-event windowing, EventCV reference path, direct C++ front end and inference entry point |
| `nrv/paced_replay.py`, `nrv/frontend_bench/` | Paced replay comparison and separate CPU allocation measurements |
| `nrv/validation/group_frontend/` | Tensor and retrieval checks, including a synthetic test covering all integer microsecond ages in a 50 ms window |

## Running the synthetic checks

On Linux with Python, NumPy, EventCV 1.0.3, a C++20 compiler and OpenSSL development headers, run these commands from the repository root. The synthetic checks use CPU only.

```bash
bash nrv/adapter/build_direct_groups.sh
python nrv/adapter/test_contract.py
python nrv/validation/group_frontend/all_ages.py
```

## Model and replay experiments

The measured Jetson environment used Python 3.12, PyTorch 2.13.0+cu132 and Triton 3.7.1. Obtain EventGeM and its submodules separately at revision `6bb40e1ebd34b42bd95d95b5271d821243a3aeb0` in `vendor/Event-GeM/`. Follow its dependency instructions and place the upstream projection head at `models/eventgem.pt`. [EventGeM source](https://github.com/AdamDHines/Event-GeM/tree/6bb40e1ebd34b42bd95d95b5271d821243a3aeb0) · [Projection head](https://huggingface.co/AdamHines/eventgem)

For inference on a compatible decoded frame stream, select `--attention-backend triton_fp32 --frontend direct_groups` in `nrv/adapter/nrv_infer.py`. The paired reference configuration uses `--attention-backend triton_fp32 --frontend eventcv`. The original attention implementation is selectable with `--attention-backend eager`.

The physical replay harness expects the original lab stream, gallery and validation receipts. This source release includes aggregate measurements. Reproducing those specific trials requires those inputs separately. The Brisbane scripts use the [public Brisbane-Event-VPR dataset](https://huggingface.co/datasets/TobiasRobotics/brisbane-event-vpr).

## Recorded results

With strict FP32 attention fixed, the mean front-end time fell from 39.27 to 19.46 ms. Mean time from window readiness to result publication fell from 103.18 to 73.61 ms. Each front end ran four times on the same 0.483-second recording, with four eligible windows per run. The direct path matched the complete input tensors on 14 usable windows from three physical recordings. On the matched retrieval replay, all four descriptors and 20 scores were identical. These timings describe short replay workloads. [Front-end timings](nrv/results/frontend_paced/stages.csv) · [Allocation measurements](nrv/results/frontend_allocations/per_window.csv) · [Integrated attention timings](nrv/results/paced_backend_comparison/stages.csv) · [Attention-core and block timings](attention_bench/results/timing/scope_times.csv)

## Papers and public background

- Hines et al., *EventGeM: Global-to-Local Feature Matching for Event-Based Visual Place Recognition*. This is the retrieval baseline. [arXiv paper](https://arxiv.org/abs/2603.05807)
- Burkhardt, Schaefer and Leutenegger, *SuperEvent: Cross-Modal Learning of Event-based Keypoint Detection for SLAM*, ICCV 2025. This is the underlying event-feature model. [CVF paper and PDF](https://openaccess.thecvf.com/content/ICCV2025/html/Burkhardt_SuperEvent_Cross-Modal_Learning_of_Event-based_Keypoint_Detection_for_SLAM_ICCV_2025_paper.html)
- Cha et al., *LP5X-PIM Sim: A High-Fidelity HW/SW Integrated Simulator for LPDDR5X-PIM*. Public background reading. [arXiv paper](https://arxiv.org/abs/2606.00636) · [Author-posted PDF](https://arxiv.org/pdf/2606.00636)
- Samsung's LPDDR5X-PIM presentation appears in the HOT CHIPS 2026 memory session. [Official conference program](https://hotchips.org/advance-program/?v=2026)

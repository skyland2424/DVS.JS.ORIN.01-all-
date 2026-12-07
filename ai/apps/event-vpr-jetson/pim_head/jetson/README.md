# Jetson row-publication benchmark

This benchmark compares the complete two-projection EventGeM head at INT8 and INT4 with native CUDA controls on a Jetson Orin Nano 8 GB. The GPU input and final normalized descriptor stay at the same boundaries for all methods. In the PIM proxy, a GPU producer waits for a CPU request, observes the modeled per-row deadlines, reduces eight INT32 lanes, writes the result into mapped memory and signals one blocking CUDA event after all stores. The CPU consumes the buffer after completion. The producer emulates delivery of the bank results. The LPDDR5 operations up to that point are modeled.

## Inputs

Use the 2,048-dimensional FP32 **pooled features before the residual head** and the pinned EventGeM projection checkpoint. A final normalized descriptor has the same dimension and represents a different tensor. The project guide links the public checkpoint and upstream source. [EventGeM setup](../../README.md)

The preparation command expects an unpickled NumPy archive with `ids` (a unique Unicode string per row, shape `[N]`) and `pooled` (finite float32, shape `[N,2048]`). For the published run, use the 311 Sunset2 references followed by the 98 Morning queries in the included window manifest. [Frozen window order](../results/brisbane_windows.csv)

If you already exported the two upstream `*_features.pt` tensors for those exact selected windows, run the following from the `pim_head` directory. Set `FEATURE_DIR` to the folder containing those tensors and their `extraction.json` ID manifest. Verify the per-traversal extraction IDs before assigning the IDs to the feature rows.

```bash
python - <<'PY'
import csv, json, os
from pathlib import Path
import numpy as np
import torch

directory = Path(os.environ["FEATURE_DIR"])
with Path("results/brisbane_windows.csv").open() as f:
    manifest = list(csv.DictReader(f))
extracted_ids = json.loads((directory / "extraction.json").read_text())["ids"]
ids = []
features = []
for traversal in ("sunset2", "morning"):
    group = [r["id"] for r in manifest if r["traversal"].lower() == traversal]
    assert group == extracted_ids[traversal]
    tensor = torch.load(directory / f"brisbane_event_{traversal}_features.pt",
                        map_location="cpu", weights_only=True)
    assert tensor.dtype == torch.float32 and tuple(tensor.shape) == (len(group), 2048)
    ids.extend(group)
    features.append(tensor.numpy())
assert ids == [r["id"] for r in manifest] and len(ids) == 409
np.savez("pooled.npz", ids=np.asarray(ids), pooled=np.concatenate(features))
PY
```

With PyTorch and NumPy installed, prepare the reusable benchmark inputs. The pinned checkpoint hash is checked by the existing project loader. This step independently derives symmetric signed nearest-even packed weights, inputs and hidden quantization scales, final INT32 lane partials, and expected normalized descriptors for both reduction orders.

```bash
OPENBLAS_NUM_THREADS=1 python jetson/prepare.py \
    --pooled pooled.npz --checkpoint /path/to/eventgem.pt --output fixture.npz
```

## Run

Generate the schedules with the included model, or use schedules produced from the same pinned configuration. [Model](../model/)

The measured host used Linux on AArch64, CUDA supporting `sm_87`, G++, and a Jetson GPU with eight streaming multiprocessors. The benchmark builds its CUDA code and CPU endpoint in a temporary directory. Point `--cuda-home` at the toolkit directory if `nvcc` is outside the default search path. Run each command in its own process on an idle Jetson, with the same power settings.

```bash
python jetson/benchmark.py --fixture fixture.npz --schedules /path/to/schedules \
    --output primary.json --reps 32 --seed 2026120767
python jetson/benchmark.py --fixture fixture.npz --schedules /path/to/schedules \
    --output replication.json --reps 24 --seed 2026120768
python jetson/benchmark.py --fixture fixture.npz --schedules /path/to/schedules \
    --output masked.json --masked --reps 12 --seed 2026120769
```

The publication arms verify the complete return payload. Every arm verifies the final descriptor against its precision-specific oracle. The default timed query set matches the twelve frozen queries when all are present. Use `--queries` to specify a different subset. Every timed arm gets 24 native INT8 heads of warmup, with two untimed repeats before recorded trials. The output JSON contains paired wall-clock samples in microseconds. Add `--trace` in a separate invocation to check row readiness, store issue, terminal completion and voluntary context switches. Traced calls include instrumentation overhead.

| Output arm | Timed behavior |
|---|---|
| `gpu` | Native INT8 or packed INT4 CUDA graph |
| `literal_row` | Issue each four-byte store when its final sum is ready (the GPU may coalesce stores) |
| `streamed_burst` | Gate groups of eight rows by their modeled 32-byte write command |
| `held_burst` | Use identical arithmetic readiness and defer publication until the final row |
| `streamed_coherent` | Use the coherent mapped path without explicit ARM cache maintenance |
| `streamed_launch` | Charge the graph launch per head, including explicit cache maintenance |
| `frozen_bulk` | Use the earlier bulk schedule with its original full-projection phase barriers |
| `masked_row` | Gate each row by its individually modeled masked write (the GPU may coalesce physical stores) |

The prearmed arms exclude the cost of starting the standby producer. Explicit ownership includes cleaning the request, cleaning and invalidating the previously dirty return area, and cache maintenance before CPU consumption. Per-row trace times describe store issue. The final event establishes completion of the full returned buffer.

"""Run the pinned global extraction and distance-export path on the two tiny HDF5 clips."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "vendor/Event-GeM"
SUPER = UPSTREAM / "eventgem/external/superevent"
RESULTS = ROOT / "results/eventgem_parity"
DATA = ROOT / "data/parity"
CHECKPOINT = ROOT / "models/eventgem.pt"
from check_global_scores import HEAD_SHA256


def unused(*args, **kwargs):
    raise RuntimeError("The parity test must not enter the legacy streaming or dataset-setup branch")


def import_extractor():
    # Upstream imports both legacy live streaming and dataset setup eagerly.
    # Neither is called for local HDF5 global retrieval. Fail if either is entered.
    live = ModuleType("eventgem.inference")
    live.stream_file = unused
    setup = ModuleType("eventgem.utils.eventlab_config")
    setup.update_config = unused
    sys.modules.update({live.__name__: live, setup.__name__: setup})
    from eventgem import feature_extraction
    return feature_extraction


def local_head(repo_id, filename):
    if (repo_id, filename) != ("AdamHines/eventgem", "eventgem.pt"):
        raise ValueError("Unexpected checkpoint request")
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != HEAD_SHA256:
        raise ValueError("Unexpected checkpoint digest")
    return str(CHECKPOINT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    os.chdir(UPSTREAM)
    sys.path[:0] = [str(UPSTREAM), str(SUPER)]
    torch.set_num_threads(2)
    # Compare FP32 arithmetic across backends without TF32 rounding.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    module = import_extractor()
    model = module.EventGeM(SimpleNamespace(
        dataset="brisbane_event", reference="sunset2", query="sunset1",
        data_root=str(DATA), ref_offset=0, query_offset=0,
        feature_out=str(RESULTS / "features"), keypoint_out=str(RESULTS / "keypoints"),
        se_config=str(SUPER / "config/super_event.yaml"),
        se_weights=str(SUPER / "saved_models/super_event_weights.pth"),
        rerun_features=True, stream=False, dt_ms=50, max_window_ms=50.0,
        keypoint_batch_size=1, top_k=10, ransac_thresh=5.0,
        inlier_weight=0.05, match_filter="mutual", match_ratio=0.8,
    ))
    model.device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    loader = torch.utils.data.DataLoader

    def local_loader(*args, **kwargs):
        kwargs["num_workers"] = 0  # Read these short clips in-process, without forking.
        return loader(*args, **kwargs)

    with patch.object(module, "hf_hub_download", local_head), patch.object(
        torch.utils.data, "DataLoader", local_loader
    ):
        model.feature_inference()
    original, _ = model.rerank_inference()
    np.save(RESULTS / "original_sim_mat.npy", original)
    if original.shape != (10, 1):
        raise ValueError(f"Expected ten references and one query, got {original.shape}")
    paths = [CHECKPOINT, Path(model.se_weights)]
    paths += [DATA / "brisbane_event" / seq / (seq + ".hdf5") for seq in ("sunset2", "sunset1")]
    metadata = dict(device=str(model.device), torch=torch.__version__, numpy=np.__version__,
                    dt_ms=model.dt_ms, max_window_ms=model.max_window_ms,
                    hot_pixel_filter="upstream defaults on each extracted clip",
                    commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (RESULTS / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Export pinned EventGeM post-head FP32 descriptors keyed by frozen window IDs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch

from run_upstream_parity import CHECKPOINT, SUPER, UPSTREAM, import_extractor, local_head


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_surface(window, path, settings, extractor):
    with h5py.File(path, 'r') as file:
        attrs = file.attrs
        if (attrs['selected_start_us'], attrs['selected_end_us_exclusive']) != (
            window['start_us'], window['end_us']
        ):
            raise ValueError(f"Window times changed for {path}")
        times = file['events/t']
        if not len(times):
            return None
        if not window['start_us'] <= times[0] <= times[-1] < window['end_us']:
            raise ValueError(f"Events outside selected interval for {path}")
    clip = extractor.EventGeMMCTS(str(path), settings, offset=window['start_us']/1000,
                                  dt_ms=50, max_window_ms=50)
    if len(clip) != 1:
        raise ValueError(f"Expected one 50 ms slice for {path}, found {len(clip)}")
    surface = clip[0]
    if not torch.isfinite(surface).all():
        raise ValueError(f"Nonfinite surface in {path}")
    return surface if torch.any(surface) else None


def export(selection_file, windows_dir, output, device, batch_size):
    selection_bytes = selection_file.read_bytes()
    selection_hash = hashlib.sha256(selection_bytes).hexdigest()
    windows = json.loads(selection_bytes)['windows']
    ids = [w['id'] for w in windows]
    if len(set(ids)) != len(ids) or any(Path(i).name != i for i in ids):
        raise ValueError('Expected distinct window IDs with no path components')
    inventory = json.loads((windows_dir/'range-manifest.json').read_text())
    if inventory.get('failures') or inventory.get('selection_sha256', selection_hash) != selection_hash:
        raise ValueError('Incomplete acquisition or mismatched selection')
    by_id = {item['id']: item for item in inventory['windows']}
    if len(by_id) != len(inventory['windows']) or set(by_id) != set(ids):
        raise ValueError('Acquisition manifest differs from scheduled IDs')

    os.chdir(UPSTREAM)
    sys.path[:0] = [str(UPSTREAM), str(SUPER)]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested GPU unavailable')
    extractor = import_extractor()
    model = extractor.EventGeM(SimpleNamespace())
    model.device = torch.device(device)
    backbone, settings = model.build_superevent_model(SUPER/'config/super_event.yaml',
                                                       SUPER/'saved_models/super_event_weights.pth', model.device)
    with patch.object(extractor, 'hf_hub_download', local_head):
        head, gamma = model.load_head(model.device)
    # A fixed-position invalid row represents a confirmed window with no usable evidence.
    vectors = np.full((len(windows), 2048), np.nan, dtype=np.float32)
    failures = {}
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            tensors, indices = [], []
            for i in range(start, min(start+batch_size,len(windows))):
                window = windows[i]
                item = by_id[window['id']]
                path = windows_dir/(window['id']+'.hdf5')
                if digest(path) != item['hdf5_sha256']:
                    raise ValueError(f'Clip hash mismatch: {path}')
                tensor = load_surface(window, path, settings, extractor)
                if tensor is None:
                    failures[window['id']] = 'empty_event_surface'
                else:
                    tensors.append(tensor)
                    indices.append(i)
            if indices:
                batch = torch.stack(tensors).to(model.device)
                shared = backbone.fpn(backbone.backbone(batch))
                pooled = extractor.pool_grid_gamma(shared.float(), gamma)
                final = head(pooled).cpu().numpy()
                if not np.isfinite(final).all() or not np.allclose(np.linalg.norm(final,axis=1),1,atol=1e-5,rtol=0):
                    raise ValueError(f"Invalid final descriptor at batch starting with {ids[start]}")
                vectors[indices] = final
            if (start // batch_size) % 12 == 0:
                print(f"{min(start+batch_size,len(windows))}/{len(windows)} windows", flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as tmp:
        np.savez(tmp, ids=np.asarray(ids), vectors=vectors, descriptor_stage='post_residual_head_l2',
                 metric='inner_product_descending', selection_sha256=selection_hash)
    Path(tmp.name).replace(output)
    meta = dict(device=device, batch_size=batch_size, windows=len(ids), invalid=failures,
                torch=torch.__version__, clip_filter='per-window EventCV hot_pixel_filter=True',
                integration_ms=50, selection_sha256=selection_hash, archive_sha256=digest(output),
                descriptor_stage='post_residual_head_l2', metric='inner_product_descending',
                eventgem_commit=subprocess.check_output(['git', '-C', UPSTREAM, 'rev-parse', 'HEAD'], text=True).strip(),
                superevent_commit=subprocess.check_output(['git', '-C', SUPER, 'rev-parse', 'HEAD'], text=True).strip(),
                acquisition_manifest_sha256=digest(windows_dir/'range-manifest.json'),
                head_sha256=digest(CHECKPOINT), trunk_sha256=digest(SUPER/'saved_models/super_event_weights.pth'))
    output.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--windows', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda', choices=['cpu','cuda'])
    p.add_argument('--batch-size', type=int, default=4)
    a=p.parse_args()
    if a.batch_size < 1:
        p.error('batch size must be positive')
    export(a.selection.resolve(), a.windows.resolve(), a.out.resolve(), a.device, a.batch_size)

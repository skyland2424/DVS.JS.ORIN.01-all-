"""Score the preselected 1-by-10 GPS fixture; return a measured global-only top-1 hit or miss."""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch

from check_global_scores import ATOL, final_vectors, load_head
from run_upstream_parity import CHECKPOINT, ROOT, SUPER, UPSTREAM, import_extractor, local_head


def main():
    fixture = ROOT/'data/geo_smoke'
    selection_file = fixture/'selection.json'
    selection = json.loads(selection_file.read_text())
    os.chdir(UPSTREAM)
    sys.path[:0] = [str(UPSTREAM), str(SUPER)]
    module = import_extractor()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    model = module.EventGeM(SimpleNamespace())
    config = SUPER/'config/super_event.yaml'
    backbone, preproc = model.build_superevent_model(config, SUPER/'saved_models/super_event_weights.pth', model.device)
    with patch.object(module, 'hf_hub_download', local_head):
        head, gamma = model.load_head(model.device)
    rows = {}
    with torch.inference_mode():
        for win in selection['windows']:
            ident = win['id']
            path = fixture/'windows'/f'{ident}.hdf5'
            with h5py.File(path, 'r') as raw:
                times = raw['events/t']
                if not len(times) or not win['start_us'] <= int(times[0]) <= int(times[-1]) < win['end_us']:
                    raise ValueError(f'{ident}: event timestamps outside selected interval')
            clip = module.EventGeMMCTS(str(path), preproc, dt_ms=50, max_window_ms=50)
            if len(clip) != 1:
                raise ValueError(f'{ident}: expected 1 slice, found {len(clip)}')
            tensor = clip[0].unsqueeze(0).to(model.device)
            if not torch.isfinite(tensor).all() or not torch.any(tensor):
                raise ValueError(f'{ident}: invalid or empty event surface')
            feature = backbone.fpn(backbone.backbone(tensor))
            rows[ident] = module.pool_grid_gamma(feature.float(), gamma).cpu()
        ref_ids = [w['id'] for w in selection['windows'] if w['traversal']=='sunset2']
        queries = [w['id'] for w in selection['windows'] if w['traversal']=='sunset1']
        if len(ref_ids)!=10 or len(queries)!=1:
            raise ValueError('Expected ten references and one query')
        q = queries[0]
        pooled = torch.cat([rows[i] for i in [*ref_ids,q]])
        final = head(pooled.to(model.device)).cpu()
        upstream_scores = (final[-1:] @ final[:-1].T).numpy()[0]
    descriptors = final_vectors(pooled.numpy(), load_head(CHECKPOINT))
    scores = (descriptors[:-1] @ descriptors[-1:].T)[:,0]
    error = float(np.max(np.abs(scores-upstream_scores)))
    if not np.isfinite(scores).all() or error>ATOL:
        raise ValueError(f'Score parity failed: {error}')
    ranks = np.argsort(-scores, kind='stable')
    if not np.array_equal(ranks,np.argsort(-upstream_scores,kind='stable')):
        raise ValueError('Rank mismatch against upstream')
    distances = {w['id']:w['query_distance_m'] for w in selection['windows']}
    positives = set(selection['positive_ids'])
    ranked = [dict(id=ref_ids[i], similarity=float(scores[i]), gps_distance_m=distances[ref_ids[i]],
                   within_radius=ref_ids[i] in positives) for i in ranks]
    result = dict(selection_sha256=hashlib.sha256(selection_file.read_bytes()).hexdigest(),
                  device=str(model.device), query=q, positive_radius_m=selection['positive_radius_m'],
                  top1_hit=ranked[0]['within_radius'], positive_ranks=[i for i,r in enumerate(ranked,1) if r['within_radius']],
                  max_abs_score_error=error, ranked=ranked)
    out = ROOT/'results/geo_smoke'
    out.mkdir(parents=True, exist_ok=True)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

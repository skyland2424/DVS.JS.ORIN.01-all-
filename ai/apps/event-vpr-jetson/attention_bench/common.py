"""Read-only access to the pinned model and the frozen Brisbane replay used by this benchmark."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from export_route_descriptors import load_surface
from run_upstream_parity import SUPER, UPSTREAM, CHECKPOINT, import_extractor, local_head

SELECTION = ROOT / 'data/route_eval/selection.json'
WINDOWS = SELECTION.parent / 'windows'
ARCHIVE = ROOT / 'results/route_eval/post_head.npz'
RESULTS = Path(__file__).resolve().parent / 'results'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError('The timing target is the Jetson CUDA device')
    os.chdir(UPSTREAM)
    sys.path[:0] = [str(UPSTREAM), str(SUPER)]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    src = import_extractor()
    model = src.EventGeM(SimpleNamespace())
    trunk, settings = model.build_superevent_model(SUPER/'config/super_event.yaml',
                     SUPER/'saved_models/super_event_weights.pth', torch.device('cuda'))
    with patch.object(src,'hf_hub_download',local_head):
        head, gamma = model.load_head('cuda')
    return src,trunk.eval(),settings,head.eval(),gamma


def rows_and_surfaces(settings, src, number=6):
    meta = json.loads((ROOT / 'results/route_eval/post_head.json').read_text())
    if sha(SELECTION) != meta['selection_sha256'] or sha(WINDOWS/'range-manifest.json') != meta['acquisition_manifest_sha256']:
        raise ValueError('Frozen replay source changed')
    windows = [w for w in json.loads(SELECTION.read_text())['windows'] if w['role']=='query']
    manifest = {w['id']:w for w in json.loads((WINDOWS/'range-manifest.json').read_text())['windows']}
    if not 1 <= number <= len(windows):raise ValueError('Invalid number of real inputs')
    inputs=[]
    for i in np.linspace(0,len(windows)-1,number,dtype=int):
        w=windows[i]
        path=WINDOWS/(w['id']+'.hdf5')
        if sha(path)!=manifest[w['id']]['hdf5_sha256']:raise ValueError(f'Clip changed: {path}')
        x=load_surface(w,path,settings,src).unsqueeze(0).contiguous()
        if x.shape!=(1,10,240,320) or x.dtype!=torch.float32:raise ValueError(f'Unexpected input: {w["id"]}')
        inputs.append((w['id'],x))
    return inputs


def encode(src,trunk,head,gamma,batch):
    features=trunk.fpn(trunk.backbone(batch))
    return head(src.pool_grid_gamma(features.float(),gamma))


def attention_modules(trunk):
    modules=[(name,module) for name,module in trunk.backbone.named_modules()
             if module.__class__.__name__=='SelfAttentionCl']
    if len(modules)!=6: raise ValueError('Expected three stages of window and grid attention')
    return modules

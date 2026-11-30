"""Compare actual EventGeM input tensors on frozen clips and genuine longer ROS context."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import eventcv
import h5py
import numpy as np
import torch

from fetch_geo_windows import BASE, Bag
from fetch_route_windows import BAGS
from run_upstream_parity import ROOT, SUPER, UPSTREAM, import_extractor

CACHE = Path('/tmp/escal-geo-index')
ROUTE = ROOT/'data/route_eval'
OUT = ROOT/'results/representation_validation'
ARCHIVE = ROOT/'env/eventcv-1.0.3-py312hf40da19_0.conda'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OfflineCache:
    """Use the original contiguous bag ranges already verified in route acquisition."""
    def read(self, stem, total, start, end, name):
        data = (CACHE/name).read_bytes()
        if len(data) != end-start:
            raise ValueError(f'Wrong cached source length for {name}')
        return data


def tensor_stats(a, b):
    d = np.abs(a.astype(np.float64)-b.astype(np.float64))
    changed = d != 0
    return dict(equal=bool(np.array_equal(a,b)), changed_elements=int(changed.sum()),
                total_elements=int(d.size), changed_fraction=float(changed.mean()),
                max_abs_error=float(d.max()), mean_abs_error=float(d.mean()),
                relative_l2=float(np.linalg.norm(d.ravel())/max(np.linalg.norm(a.astype(float).ravel()), 1e-30)),
                nonzero_left=int(np.count_nonzero(a)), nonzero_right=int(np.count_nonzero(b)))


def raw_window(args, window, mask):
    rd = eventcv.open(str(args),sensor_size=(346,260),time_unit='us').mask(mask)
    return rd.slice(t0_ms=window['start_us']/1000, t1_ms=window['end_us']/1000).numpy()


def run():
    torch.set_num_threads(1)
    os.chdir(UPSTREAM)
    sys.path[:0]=[str(UPSTREAM),str(SUPER)]
    extractor=import_extractor()
    config=extractor.EventGeM(SimpleNamespace()).load_superevent_config(SUPER/'config/super_event.yaml')
    upstream=extractor.EventGeMMCTS
    original_open=eventcv.open
    def render(path,window,mask=None):
        def fixed(path,*args,**kwargs):
            kwargs.update(sensor_size=(346,260),time_unit='us',hot_pixel_filter=False)
            return original_open(path,*args,**kwargs).mask(mask)
        if mask is None:
            ds=upstream(str(path),config,offset=window['start_us']/1000,dt_ms=50,max_window_ms=50)
        else:
            with patch.object(eventcv,'open',fixed):
                ds=upstream(str(path),config,offset=window['start_us']/1000,dt_ms=50,max_window_ms=50)
        return ds[0].numpy(),list(map(int,ds.get_offsets())),ds.stream.time_span_ms
    selection=json.loads((ROUTE/'selection.json').read_text())
    summary=[]
    for label in ('sunset2','morning'):
        windows=[w for w in selection['windows'] if w['traversal']==label]
        bag=Bag(label,OfflineCache())
        pixels=np.loadtxt(OUT/(label+'_hot_pixels.txt'),delimiter=',',dtype=int).reshape(-1,2)
        mask=np.ones((260,346), bool)
        mask[pixels[:,1],pixels[:,0]]=False
        for w in (windows[0],windows[len(windows)//2],windows[-1]):
            meta=json.loads((ROUTE/'window_provenance'/(w['id']+'.json')).read_text())
            first,last=meta['first_chunk'],meta['last_chunk']
            # Include every available neighboring cached range up to 0.3 s on either side.
            # The original selection deliberately cached the chunks straddling the target.
            while first>0 and bag.starts[first]-w['start_us']> -300_000 and (CACHE/f'{bag.stem}-{first-1}.chunk').is_file(): first-=1
            while last+1<len(bag.starts) and bag.starts[last]-w['end_us']<300_000 and (CACHE/f'{bag.stem}-{last+1}.chunk').is_file(): last+=1
            parts=[bag.read_events(i) for i in range(first,last+1)]
            data=np.concatenate([v for v,_ in parts]); times=np.concatenate([t for _,t in parts])
            if not np.all(times[1:]>=times[:-1]) or not (times[0]<w['start_us']<w['end_us']<times[-1]): raise ValueError(w['id'])
            clip=ROUTE/'windows'/(w['id']+'.hdf5')
            with TemporaryDirectory() as td:
                context=Path(td)/'context.h5'
                with h5py.File(context,'w') as f:
                    f.attrs.update(timestamp_scale_ms=0.001,width=np.uint64(346),height=np.uint64(260))
                    g=f.create_group('events');g['t']=times
                    for k in ('x','y','p'):g[k]=data[k]
                local,offsets,_=render(clip,w)
                official_clip,_,_=render(clip,w,mask); official_context,_,_=render(context,w,mask)
                context_auto,_,_=render(context,w)
                clip_events=raw_window(clip,w,mask); ctx_events=raw_window(context,w,mask)
                assert np.array_equal(clip_events,ctx_events)
                if not np.array_equal(official_clip,official_context):raise ValueError(f'Fixed-mask crop mismatch {w["id"]}')
                # Compare genuinely different time slices as a boundary negative control.
                shifted={**w,'start_us':w['start_us']+5_000,'end_us':w['end_us']+5_000}
                shifted_surface,_,_=render(context,shifted,mask)
                if np.array_equal(shifted_surface,official_context):raise ValueError('Shift negative-control unexpectedly equal')
                with h5py.File(clip) as f:
                    t=f['events/t'][:]
                record=dict(id=w['id'],traversal=label,start_us=w['start_us'],end_us_exclusive=w['end_us'],
                            context_start_us=int(times[0]),context_last_us=int(times[-1]),
                            start_phase_vs_video_origin_us=(w['start_us']-selection['traversals'][label]['event_clock_gps_origin_us'])%50_000,
                            source_first_chunk=first,source_last_chunk=last,source_start_byte=bag.positions[first],
                            source_end_byte_exclusive=bag.positions[last+1],source_url=f'{BASE}/{bag.stem}.bag',
                            context_duration_ms=float((times[-1]-times[0])/1000),
                            events_clip=len(t),events_after_fixed_mask=len(clip_events),
                            first_event_minus_selected_start_us=int(t[0])-w['start_us'],
                            end_exclusive_minus_last_event_us=w['end_us']-int(t[-1]),
                            filtered_event_columns_equal=True, tensor_shape=list(local.shape),
                            crop_top_left_bottom_right=offsets, tensor_dtype=str(local.dtype),
                            clip_fixed_vs_continuous_context_fixed=tensor_stats(official_clip,official_context),
                            clip_automatic_vs_clip_fixed=tensor_stats(local,official_clip),
                            clip_automatic_vs_context_automatic=tensor_stats(local,context_auto),
                            context_fixed_vs_5ms_shifted=tensor_stats(official_context,shifted_surface))
                summary.append(record)
                print(record['id'],record['context_duration_ms'],record['clip_automatic_vs_clip_fixed'],flush=True)
    cfg=(UPSTREAM/'pixi.lock').read_text()
    assert ARCHIVE.name in cfg and digest(ARCHIVE) in cfg
    report=dict(schema_version=1,source='frozen route timing; no new inference or selection',
                selection_sha256=digest(ROUTE/'selection.json'),eventcv_version=importlib.metadata.version('eventcv'),
                installed_native_extension_sha256=digest(next(Path(eventcv.__file__).parent.glob('_rust*.so'))),
                pinned_conda_artifact=ARCHIVE.name,pinned_conda_sha256=digest(ARCHIVE),
                clock='integer ROS event microseconds; explicit width=346 height=260, x column and y row; pass origin in milliseconds via start_us/1000. MCTS integration and stride 50 ms; crop from pinned EventGeMMCTS and merged SuperEvent config.',
                variants={'frozen':'Unmodified EventGeMMCTS with hot_pixel_filter=True on individual 50ms HDF5 clips.',
                          'fixed':'Unchanged upstream model-input crop; replace only reader creation with timestamp/sensor-size explicit eventcv.open(hot_pixel_filter=False).mask(keep_yx); use dataset provided per-traversal (x,y) list. Identical mask for long context and clip.',
                          'context_auto':'Unmodified EventGeMMCTS; learns one automatic hot-pixel mask across all genuine contiguous events in the tested local context.',
                          'shifted':'Same fixed mask, original continuous context, selected start and end plus 5000 us.'},
                fixed_mask_sources={k:dict(url=BASE+'/'+BAGS[k][0]+'_hot_pixels.txt',sha256=digest(OUT/(k+'_hot_pixels.txt')),count=len((OUT/(k+'_hot_pixels.txt')).read_text().splitlines())) for k in ('sunset2','morning')},
                sample_rule='First, middle (floor n/2), last scheduled nonmissing GPS window per traversal, no score-based choice.',
                limitation='Local contiguous contexts from cached complete ROS chunks bracket each interval. No traversal-wide automatic mask has been fitted or validated. Short clip origin clamping can move the implicit grid to the first event; window raw contents verified separately.',
                windows=summary)
    (OUT/'tensor_validation.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')

if __name__=='__main__': run()

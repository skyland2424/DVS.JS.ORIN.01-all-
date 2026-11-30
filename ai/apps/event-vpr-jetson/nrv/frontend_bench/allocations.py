"""Measure standalone CPU allocator requests and distinct explicit intermediates on accepted NRV windows."""
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'adapter'))
from contract import GROUP, WindowBuilder, records, expand, represent

SOURCE=ROOT/'data/functional/frames.bin'


def read_windows():
    if SOURCE.stat().st_size > 32*1024**2: raise ValueError('Unexpected pilot source size')
    windows={};builder=WindowBuilder()
    for frame in records(SOURCE):
        for w in builder.feed(frame):
            if not w.reasons:windows[f'w{w.index:06d}']=w
    return windows


def standalone(frontend):
    if frontend=='eventcv': return represent
    from direct_groups import initialize, represent_groups
    initialize()
    return represent_groups


class Stats(ctypes.Structure):
    _fields_=[(key,ctypes.c_uint64) for key in ('successful_allocation_requests','cumulative_requested_bytes','live_requested_bytes_at_return','peak_concurrent_requested_bytes','tracker_overflow')]


def child(frontend,ident):
    windows=read_windows();w=windows[ident]
    measure=standalone(frontend)
    lib=ctypes.CDLL(None); start=lib.frontend_counter_begin; end=lib.frontend_counter_end
    start.argtypes=[];start.restype=None;end.argtypes=[ctypes.POINTER(Stats)];end.restype=None
    if lib.frontend_counter_selftest()!=1: raise RuntimeError('Allocator self-test failed')
    phases=[]
    for phase in ('first_call','repeated_call'):
        gc.collect()
        record=Stats();pointer=ctypes.pointer(record)
        rss0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        start()
        tensor,info=measure(w)
        end(pointer)
        rss1=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if record.tracker_overflow or not tensor.flags.c_contiguous:raise ValueError('Invalid measurement')
        phases.append({'phase':phase,'malloc_family':{k:int(getattr(record,k)) for k,_ in record._fields_},
                       'process_lifetime_rss_high_water_before':rss0,'process_lifetime_rss_high_water_after':rss1,
                       'returned_tensor_bytes':tensor.nbytes,'metadata':info})
        del tensor,info
    gc.collect()
    # Separate pass: Python/PyDataMem-visible objects. Native allocations may be untracked;
    # neither this nor malloc-family counts may be added to the other.
    tracemalloc.start(1); baseline=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
    tensor,info=measure(w)
    retained,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    result={'window':ident,'frontend':frontend,'phases':phases,
            'python_numpy_tracemalloc_repeated_call':{'peak_over_baseline_bytes':peak-baseline,
                'retained_over_baseline_at_return_bytes':retained-baseline,
                'peak_minus_retained_at_return_bytes':peak-retained}}
    print(json.dumps(result,allow_nan=False))


def inspect_window(w):
    rows=expand(w)
    e=len(rows); g=w.count
    # Exclude allocation profiling from all diagnostic microtimings. Compute the reference
    # producer's exact event hash, including its required time spent materializing bytes.
    hash_passes=[]
    for _ in range(6):
        t=time.perf_counter_ns()
        payload=rows.astype('<i8',copy=False).tobytes();t1=time.perf_counter_ns()
        sha=hashlib.sha256(payload).hexdigest();t2=time.perf_counter_ns()
        hash_passes.append({'row_bytes_copy_ms':(t1-t)*1e-6,'sha256_ms':(t2-t1)*1e-6,
                            'combined_ms':(t2-t)*1e-6})
        del payload
    pix=rows[:,1]*320+rows[:,0]
    return {'groups':g,'decoded_frames':w.nframes,'expanded_logical_events':e,'positive_events':int(rows[:,3].sum()),
            'negative_events':int(e-rows[:,3].sum()),'unique_reduced_pixels_touched':int(np.unique(pix).size),
            'unique_reduced_pixel_polarities_touched':int(np.unique(2*pix+rows[:,3]).size),
            'reference_diagnostic_event_hash_ms_5_warm_trials':{k:statistics.median([h[k] for h in hash_passes[1:]]) for k in hash_passes[0]},
            'canonical_event_sha256':sha,'known_eventcv_materializations_bytes':{
                'decoded_group_bytes_join':g*GROUP.itemsize,'group_timestamps':g*8,'unpacked_masks':g*8,
                'nonzero_index_arrays':e*2*np.dtype(np.intp).itemsize,'full_int64_xytp_table':rows.nbytes,
                'canonical_hash_bytes_copy':len(rows)*32,'dense_output_fp32':10*240*320*4,
                'dense_tensor_hash_copy':10*240*320*4},
            'nb_input_payload_bytes':sum(len(f.data) for f in w.frames)}


def main(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'allocations.json').exists():raise FileExistsError(out/'allocations.json')
    windows=read_windows();summary={}
    audited={}
    for k,w in windows.items():
        audited[k]=inspect_window(w)
        summary[k]={}
        for frontend in ('eventcv','direct_groups'):
            env=dict(os.environ,LD_PRELOAD=str(HERE/'alloc_counter.so'),OPENBLAS_NUM_THREADS='1')
            run=subprocess.run([sys.executable,__file__,'--child',frontend,k],env=env,capture_output=True,text=True,timeout=60)
            if run.returncode:raise RuntimeError(run.stderr[-1800:])
            record=json.loads(run.stdout.splitlines()[-1]); summary[k][frontend]=record
            meta=record['phases'][1]['metadata']
            assert meta['expanded_events']==audited[k]['expanded_logical_events'] and meta['events_sha256']==audited[k]['canonical_event_sha256']
        aa,bb=[summary[k][f]['phases'][1]['metadata'] for f in ('eventcv','direct_groups')]
        if aa['tensor_sha256']!=bb['tensor_sha256'] or aa['after_hot_pixel_events']!=bb['after_hot_pixel_events']:
            raise ValueError('Instrumented frontends diverged')
    result={'method':'Fresh glibc process per input and frontend, local counter enabled only around production CPU represent() call. First and repeated calls and a separate tracemalloc pass. Full capture, WindowBuilder, model, GPU, ranked output, and file I/O excluded. Source windows have real group payloads. No allocation probe active during timed paced replay.',
       'allocation_semantics':'LD_PRELOAD counts successful malloc/calloc/realloc/memalign/aligned_alloc/posix_memalign requests, sum of requested bytes, peak concurrently outstanding bytes allocated in this call, and retained call allocations at return. A realloc counts its full new requested size. Does not count every Python small object, library arena suballocations, direct mmap, mapped input, stack storage, or physical DRAM traffic. Fixed counter storage and process-wide mutex make this an intrusive diagnostic, not a timing run. Python tracemalloc is an independent view, not additive. RSS is cumulative process high-water and can remain flat when memory is reused.',
       'materialization_semantics':'Named array buffer sizes from the production implementation and independently counted inputs. Array volumes are logical values, not simultaneously live sizes or measured read/write transactions. EventCV-internal representation buffers and temporary indexing arrays are not exhaustively enumerated. Direct implementation reports separately full-row-table bytes, scratch and bounded row staging, dense output and canonical bytes hashed. SHA copy+hash reference microtiming uses the exact ndarray.tobytes + hashlib operation, measured separately (5 warmed trials, median); direct native EVP timing excludes row formatting and is not identical in scope.',
       'input_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'windows':audited,'records':summary}
    (out/'allocations.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('ALLOCATIONS_COMPLETE',out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--child',nargs=2,metavar=('FRONTEND','ID'))
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.child:child(*args.child)
    elif args.out:main(args.out)
    else:ap.error('Missing --out')

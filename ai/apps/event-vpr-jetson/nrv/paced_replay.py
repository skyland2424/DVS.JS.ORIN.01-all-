"""Replay a fixed decoded NRV stream through the production live queue with translated monotonic deadlines."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'adapter'))
from contract import HEADER, WindowBuilder, records


def dump(p, d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def stats(values):
    if not values:return {'n':0}
    return {'n':len(values),'mean':float(np.mean(values)),'p50':float(np.median(values)),
            'p95':float(np.percentile(values,95)), 'max':float(np.max(values))}


def membership(frames, shift):
    builder=WindowBuilder()
    windows={}
    for fr in frames:
        for w in builder.feed(replace(fr,ready=fr.ready+shift)):
            windows[f'w{w.index:06d}']=(w.digest.hexdigest(), sorted(w.reasons), w.start-shift)
    if builder.cur is not None and builder.prev.ready>=builder.cur.start:
        w=builder.cur
        windows[f'w{w.index:06d}']=(w.digest.hexdigest(), sorted(w.reasons | {'no_end_watermark'}), w.start-shift)
    return builder.stream_hash.hexdigest(),windows


def clock_sleep(deadline_ns):
    # Never deliver a frame before its mapped recorded availability instant.
    while True:
        remaining=deadline_ns-time.monotonic_ns()
        if remaining<=0:return
        time.sleep(remaining*1e-9)


def run_trial(rundir, backend, args, frames, original, frontend=None):
    rundir.mkdir(parents=True,exist_ok=False)
    output=rundir/'production'
    timeline=frames[0].ready
    child_env=dict(os.environ,OPENBLAS_NUM_THREADS='1')
    enter=time.monotonic_ns()
    with tempfile.TemporaryDirectory(prefix='paced-stream-',dir=rundir) as td, (rundir/'worker.log').open('w') as log:
        tmp=Path(td);stage=tmp/'frames.bin';stage.touch()
        command=[sys.executable,str(ROOT/'adapter/nrv_infer.py'),'--device','cuda',
                 '--attention-backend',backend,'--mode','live','--input',str(stage),'--out',str(output),
                 '--gallery',str(args.gallery),'--wait-seconds','90']
        if frontend is not None:
            command.extend(['--frontend', frontend])
        proc=subprocess.Popen(command,stdout=log, stderr=subprocess.STDOUT,env=child_env)
        try:
            while not (output/'ready.json').is_file():
                if proc.poll() is not None:raise RuntimeError('Worker exited during initialization: '+str(rundir/'worker.log'))
                if time.monotonic_ns()-enter>180_000_000_000:raise TimeoutError('Cold initialization timeout')
                time.sleep(.005)
            ready=load(output/'ready.json')
            ready_observed=time.monotonic_ns()
            new_origin=ready_observed+75_000_000
            shift=new_origin-timeline
            late=[];actuals=[]
            # Match the capture bridge's frame flush boundary using a single contiguous payload.
            # Prepare translated headers outside timing. The reference file remains unmodified.
            prepared=[HEADER.pack(fr.ready+shift,fr.raw_index,fr.sensor,fr.period,fr.count,fr.discontinuous,fr.segment)+fr.data for fr in frames]
            with stage.open('ab', buffering=0) as sink:
                for fr,payload in zip(frames,prepared):
                    target=fr.ready+shift
                    clock_sleep(target)
                    if sink.write(payload)!=len(payload):raise OSError('Short replay write')
                    actual=time.monotonic_ns()
                    late.append((actual-target)/1e6)
                    actuals.append(actual)
            (tmp/'complete.json').write_text('{"status":"ok"}\n')
            proc.wait(timeout=90)
            if proc.returncode:raise RuntimeError(f'{backend} worker returned {proc.returncode}: {rundir}/worker.log')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    production=load(output/'run.json');rows=[json.loads(x) for x in (output/'windows.jsonl').read_text().splitlines()]
    shifted_hash,expected=membership(frames,shift)
    if production['input_sha256']!=shifted_hash or production['record_stream_sha256']!=shifted_hash:
        raise ValueError('Paced capture did not traverse full translated byte stream')
    keyed={r['id']:r for r in rows}
    if len(keyed)!=len(rows) or set(expected)!=set(keyed) or set(expected)!=set(original):
        raise ValueError('Missing/duplicate/added scheduled windows')
    for ident,(membership_hash,reasons,origin) in expected.items():
        r=keyed[ident]
        if (r['membership_sha256'],sorted(r['reasons']),r['evidence_start_ns']-shift)!=(membership_hash,reasons,origin):
            raise ValueError(f'Window mismatch: {ident}')
        if (reasons,origin)!=original[ident][1:]:
            raise ValueError(f'Reversible clock translation changed source window {ident}')
    desc=[r for r in rows if r['status']=='descriptor']
    if not desc:raise RuntimeError('Trial published no descriptors')
    end=max(frames[-1].ready+shift,max(r['published_monotonic_ns'] for r in desc))
    window_completion=[r['published_monotonic_ns'] for r in sorted(desc,key=lambda r:r['index'])]
    stage_keys=('service_ms','queue_wait_ms','assembly_active_ms','expansion_ms','representation_ms','host_to_device_ms',
                'backbone_fpn_ms','pool_head_normalization_ms','device_to_host_ms','matching_ms','publication_ms',
                'host_window_end_to_publication_ms','host_watermark_to_publication_ms')
    if frontend is not None:
        if production.get('frontend') != frontend or production.get('attention_backend') != 'triton_fp32':
            raise ValueError('Front end or fixed encoder configuration changed')
        stage_keys += ('frontend_wall_ms',)
        if any(r.get('frontend_wall_ms') is None for r in desc):
            raise ValueError('Missing full frontend wall timing')
    metrics={k:stats([r[k] for r in desc if r.get(k) is not None]) for k in stage_keys}
    deliver_by_time={fr.ready+shift:actual for fr,actual in zip(frames,actuals)}
    for rank,r in enumerate(sorted(desc,key=lambda v:v['index'])):
        r['actual_watermark_write_to_publication_ms']=(r['published_monotonic_ns']-deliver_by_time[r['crossing_host_ready_ns']])/1e6
        r['issued_order_in_trial']=rank
        if 'service_ms' not in r:raise ValueError('Missing production worker service timing')
    metrics['actual_watermark_write_to_publication_ms']=stats([r['actual_watermark_write_to_publication_ms'] for r in desc])
    for r in desc:
        if (r['events_sha256'],r['tensor_sha256']) != args.expected_tensors.get(r['id']):
            raise ValueError('Same replay did not reproduce previously validated unpaced tensor: '+r['id'])
    golden_dir=ROOT/'validation/physical_backend_comparison'/backend
    golden_rows={r['id']:r for r in (json.loads(line) for line in (golden_dir/'windows.jsonl').read_text().splitlines())}
    gold_parity=[]
    with np.load(golden_dir/'descriptors.npz',allow_pickle=False) as g, np.load(output/'descriptors.npz',allow_pickle=False) as ours:
        golden_vectors=dict(zip(g['ids'],g['vectors']))
        for ident,vector in zip(ours['ids'].tolist(),ours['vectors']):
            gr,r=golden_rows[ident],keyed[ident]
            err=float(np.max(np.abs(vector-golden_vectors[ident])))
            if not np.allclose(vector,golden_vectors[ident],atol=1e-6,rtol=1e-5) or gr['best_id']!=r['best_id'] or abs(gr['best_score']-r['best_score'])>1e-5:
                raise ValueError(f'Paced/unpaced output mismatch {backend}/{ident}: {err}')
            gold_parity.append(dict(id=ident,max_abs_descriptor_delta=err,top1_agree=True))
    if not all(r.get('inference_thread_id')==production['initialization']['warmup_thread_id'] for r in desc):
        raise ValueError('Inference did not use warmed production worker')
    output_times=np.diff(window_completion)/1e6
    info={'source_type':'paced prerecorded decoded NRV frames; production live queue; no camera',
          'backend':backend,'frontend':frontend or 'eventcv','monotonic_shift_ns':shift, 'recorded_origin_ns':timeline,'translated_origin_ns':new_origin,
          'original_decoded_input_sha256':digest(args.input),'translated_input_sha256':shifted_hash,
          'observed_ready_after_child_launch_ms':(ready_observed-enter)/1e6,
          'producer_frame_completion_lateness_ms':stats(late),'n_source_frames':len(frames),
          'gallery_sha256':digest(args.gallery),'n_gallery_rows':args.gallery_rows,'recording_span_ms':(frames[-1].ready-timeline)/1e6,
          'scheduled_windows':len(expected),'completion_counts':production['completion_counts'],'n_descriptors':len(desc),
          'before_final_frame_deadline':sum(r['published_monotonic_ns']<=frames[-1].ready+shift for r in desc),
          'source_span_including_drain_ms':(end-new_origin)/1e6,'completions_per_s_including_drain':len(desc)*1e9/(end-new_origin),
          'all_publication_spacing_ms':stats(output_times.tolist()),'stage_ms':metrics,
          'queue_metrics':production.get('queue_metrics'),'memory_bytes':production.get('memory_bytes'),
          'initialization':production.get('initialization',ready.get('initialization')),
          'canonical_membership_sha256_by_id':{i:x[0] for i,x in original.items()},
          'status_by_id':{r['id']:r['status'] for r in rows},'vs_unpaced_same_backend':gold_parity,
          'desc_ids':[r['id'] for r in desc],'consumer_ready':ready}
    dump(rundir/'pacing.json',info)
    with (rundir/'producer_deadlines.csv').open('w') as f:
        f.write('ordinal,recorded_frame_ready_ns,mapped_deadline_ns,write_complete_ns\n')
        for fr,actual in zip(frames,actuals):
            f.write(f'{fr.ordinal},{fr.ready},{fr.ready+shift},{actual}\n')
    return info,desc


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--comparison',choices=['attention','frontend'],default='attention',
                    help='Vary attention with reference preprocessing, or vary the front end with strict FP32 attention fixed.')
    ap.add_argument('--input', type=Path, default=ROOT/'data/functional/frames.bin')
    ap.add_argument('--gallery',type=Path,default=ROOT/'validation/recording_readiness/smoke_gallery/descriptors.npz')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pairs',type=int,default=4,choices=[2,4])
    a=ap.parse_args(); a.input=a.input.resolve();a.gallery=a.gallery.resolve()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError(f'Choose an empty output directory: {out}')
    with np.load(a.gallery,allow_pickle=False) as g:a.gallery_rows=len(g['ids'])
    allowed=[ROOT/'data/functional'/name for name in ('frames.bin','replay_frames.bin')]
    if a.input not in allowed or not 0 < a.input.stat().st_size <= 32*1024**2:
        raise ValueError('Paced pilot requires the bounded validated functional file, 1 byte to 32 MiB')
    if digest(a.input) != load(ROOT/'results/functional_replay/run.json')['record_stream_sha256']:
        raise ValueError('Pilot recording has changed')
    frames=[]
    for frame in records(a.input):
        if len(frames)>=4096 or (frames and frame.ready-frames[0].ready>2_000_000_000):
            raise ValueError('Pilot budget exceeded (4,096 decoded frames or 2 seconds source duration)')
        frames.append(frame)
    if not frames:raise ValueError('Empty input')
    source_hash,original=membership(frames,0)
    if source_hash!=digest(a.input):raise ValueError('Source serialization mismatch')
    archived = ROOT/'results/functional_replay/windows.jsonl'
    if a.input != (ROOT/'data/functional/frames.bin').resolve() and a.input != (ROOT/'data/functional/replay_frames.bin').resolve():
        raise ValueError('This benchmark is frozen to the validated functional input')
    archive_rows=[json.loads(r) for r in archived.read_text().splitlines()]
    a.expected_tensors={v['id']:(v['events_sha256'],v['tensor_sha256']) for v in archive_rows if v['status']=='descriptor'}
    before=digest(ROOT/'adapter/nrv_infer.py')
    frontend_files = ['contract.py','nrv_infer.py'] + (['direct_groups.py','direct_groups.cpp','libdirect_groups.so'] if a.comparison=='frontend' else [])
    code_hashes = {name: digest(ROOT/'adapter'/name) for name in frontend_files}
    arms = ['eventcv','direct_groups'] if a.comparison=='frontend' else ['eager','triton_fp32']
    baseline,candidate=arms
    allruns=[]; descrows=defaultdict(list)
    for p in range(a.pairs):
        result={}
        order=arms if p%2==0 else list(reversed(arms))
        for j,backend in enumerate(order):
            folder=out/f'pair_{p:02d}_{j}_{backend}'
            if a.comparison=='frontend':
                info,rows=run_trial(folder,'triton_fp32',a,frames,original,frontend=backend)
            else:
                info,rows=run_trial(folder,backend,a,frames,original)
            if digest(ROOT/'adapter/nrv_infer.py')!=before:raise ValueError('Production inference changed during experiment')
            descrows[backend].extend(rows)
            result[backend]=(info,rows,folder)
            print(folder.name,info['completion_counts'],info['stage_ms']['host_watermark_to_publication_ms'],flush=True)
        arows={r['id']:r for r in result[baseline][1]}
        brows={r['id']:r for r in result[candidate][1]}
        paired=[]
        with np.load(result[baseline][2]/'production/descriptors.npz') as ea, np.load(result[candidate][2]/'production/descriptors.npz') as tr:
            ev=dict(zip(ea['ids'],ea['vectors']));tv=dict(zip(tr['ids'],tr['vectors']))
        for i in sorted(arows.keys()&brows.keys()):
            er,br=arows[i],brows[i]
            if (er['tensor_sha256'],er['events_sha256'])!=(br['tensor_sha256'],br['events_sha256']):
                raise ValueError(f'Different representation for same paced replay window {i}')
            err=float(np.max(np.abs(ev[i]-tv[i])))
            paired.append(dict(id=i,max_abs_descriptor_delta=err,both_same_top1=er['best_id']==br['best_id'],
                               best_score_abs_delta=abs(er['best_score']-br['best_score']),
                               matching_services_ms={baseline:er['service_ms'],candidate:br['service_ms']},
                               matching_close_to_publication_ms={baseline:er['host_window_end_to_publication_ms'],candidate:br['host_window_end_to_publication_ms']},
                               matching_watermark_to_publication_ms={baseline:er['host_watermark_to_publication_ms'],candidate:br['host_watermark_to_publication_ms']},
                               watermark_delta_ms_baseline_minus_candidate=er['host_watermark_to_publication_ms']-br['host_watermark_to_publication_ms']))
            if a.comparison=='attention':
                paired[-1]['watermark_delta_ms_eager_minus_strict'] = paired[-1]['watermark_delta_ms_baseline_minus_candidate']
            if a.comparison=='frontend':
                paired[-1]['matching_frontend_wall_ms']={baseline:er['frontend_wall_ms'],candidate:br['frontend_wall_ms']}
        allruns.append({'order':order,'runs':{k:v[0] for k,v in result.items()},'paired_descriptors':paired})
    metrics={}
    for backend,rows in descrows.items():
        runs=[a['runs'][backend] for a in allruns]
        completion_counts=Counter()
        for run in runs: completion_counts.update(run['completion_counts'])
        completed=sorted({r['id'] for r in rows})
        fields=list(runs[0]['stage_ms'])
        def subset_lats(is_first):
            data=[r for r in rows if (r['issued_order_in_trial']==0) == is_first]
            selected=('service_ms','host_window_end_to_publication_ms','host_watermark_to_publication_ms','actual_watermark_write_to_publication_ms')
            return {'ids':sorted({r['id'] for r in data}),**{k:stats([r[k] for r in data]) for k in selected}}
        metrics[backend]={'attempted_windows':sum(r['scheduled_windows'] for r in runs),'status_counts':dict(completion_counts),
             'unique_completed_ids':completed,'n_runs':len(runs),
             'eligible_windows_total_across_repetitions':len(a.expected_tensors)*len(runs),
             'first_published_in_trial':subset_lats(True),'subsequent_in_trial':subset_lats(False),
             'pooled_window_latencies_ms':{k:stats([r[k] for r in rows if r.get(k) is not None]) for k in fields},
             'per_run_completion_rate':stats([r['completions_per_s_including_drain'] for r in runs]),
             'per_run_source_span_including_drain_ms':stats([r['source_span_including_drain_ms'] for r in runs])}
    if any(digest(ROOT/'adapter'/name)!=sha for name,sha in code_hashes.items()):
        raise ValueError('Frontend code changed during benchmark')
    dump(out/'summary.json',{'source_code_sha256':code_hashes,'comparison':a.comparison,'arms':arms,'protocol':'Alternating AB/BA, fresh warmed production process per run. External writer flushes decoded records at absolute CLOCK_MONOTONIC deadlines = original frame-ready + one constant offset. Source timestamps are invertibly translated; window/stride unchanged; actual write lateness retained. Each source frame, native timestamp, raw index, payload and relative arrival preserved. File-tail polling, queue scheduling, representation, encoding, five-row gallery and in-process publication included in result latency; TSV/JSON persistence after publication excluded. No live sensor/decoder upstream, optical latency, independent scene repetitions or place accuracy.',
         'source_path':str(a.input),'input_sha256':source_hash,'gallery':str(a.gallery),'gallery_sha256':digest(a.gallery),
         'production_sha256':before,'unique_recorded_stream_count':1,'unique_eligible_ids':sorted(a.expected_tensors),
         'gallery_provenance':load(a.gallery.with_name('gallery.json')),
         'timing_boundaries':'Service starts at actual consumer evaluation and ends at in-process normalized/score publication, inclusive of representation, encoder, matching and publication. Producer assembly and queue wait are separate. Window-end-to-publication uses planned end; watermark-to-publication uses scheduled decoded-ready crossing; actual variant measures from producer write syscall completion. Do not sum work on distinct threads as elapsed latency.','repeats_per_backend':a.pairs,'pooled':metrics,'pairs':allruns})
    print('PACED_REPLAY_COMPLETE',out,flush=True)


if __name__=='__main__':
    main()

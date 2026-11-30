"""Run the NRV-to-EventGeM path on a live decoded-frame tap or an independent replay."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import queue
import resource
import sys
import threading
from time import monotonic_ns as now
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from contract import WINDOW_NS, STRIDE_NS, WindowBuilder, records, represent

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from run_upstream_parity import SUPER, UPSTREAM, CHECKPOINT, import_extractor, local_head


def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class Encoder:
    def __init__(self,device,attention_backend='eager'):
        self.init_start=now()
        self.attention_backend=attention_backend
        self.device=torch.device(device)
        if attention_backend not in ('eager','triton_fp32'):
            raise ValueError(f'Unknown attention backend {attention_backend}')
        if attention_backend=='triton_fp32' and self.device.type!='cuda':
            raise ValueError('The triton_fp32 backend requires CUDA')
        self._patch=None
        self.initialization=None
        os.chdir(UPSTREAM)
        sys.path[:0]=[str(UPSTREAM),str(SUPER)]
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        self.mod=import_extractor()
        model=self.mod.EventGeM(SimpleNamespace())
        self.trunk,_=model.build_superevent_model(SUPER/'config/super_event.yaml',
                            SUPER/'saved_models/super_event_weights.pth',self.device)
        with patch.object(self.mod,'hf_hub_download',local_head): self.head,self.gamma=model.load_head(self.device)
        self.head.eval();self.trunk.eval()
        self.sync()
        self.loaded=now()
        self.attention_sites={n:m for n,m in self.trunk.backbone.named_modules()
                              if type(m).__name__=='SelfAttentionCl'}
        if len(self.attention_sites)!=6:
            raise ValueError('Expected three window and three grid SelfAttentionCl sites')
        if attention_backend=='triton_fp32':
            sys.path.insert(0,str(ROOT/'attention_bench'))
            from variants import patched
            self._patch=patched(self.trunk,attention_backend)
            self._patch.__enter__()
        self.configured=now()

    def close(self):
        if self._patch is not None:
            self._patch.__exit__(None,None,None)
            self._patch=None

    @torch.inference_mode()
    def warmup(self):
        if self.initialization is not None:
            return self.initialization
        seen={n:[] for n in self.attention_sites}
        def observed(name):
            def hook(mod,args,out):
                x=args[0]
                shape=(x.shape[0],mod.num_heads,int(np.prod(x.shape[1:-1])),mod.dim_head)
                if x.dtype!=torch.float32 or out.dtype!=torch.float32 or x.shape!=out.shape or mod.training:
                    raise RuntimeError(f'Unexpected attention warmup contract at {name}')
                seen[name].append(shape)
            return hook
        handles=[m.register_forward_hook(observed(n)) for n,m in self.attention_sites.items()]
        sample=np.zeros((10,240,320),dtype=np.float32)
        elapsed=[]
        try:
            for _ in range(2):
                start=now();self.encode(sample);elapsed.append((now()-start)/1e6)
        finally:
            for h in handles:h.remove()
        required={(768,4,25,8),(192,8,25,8),(48,16,25,8)}
        from collections import Counter as Counts
        if (any(len(shapes)!=2 or shapes[0]!=shapes[1] for shapes in seen.values())
                or Counts(shapes[0] for shapes in seen.values())!=Counts({s:2 for s in required})):
            raise RuntimeError(f'Expected each native attention specialization twice per forward: {seen}')
        self.sync()
        finished=now()
        cache=os.environ.get('TRITON_CACHE_DIR')
        self.initialization=dict(model_load_ms=(self.loaded-self.init_start)/1e6,
            backend_setup_ms=(self.configured-self.loaded)/1e6,warmup_pass_ms=elapsed,
            total_init_wall_ms=(finished-self.init_start)/1e6,all_six_sites_warmed=True,
            specialization_shapes=sorted(required),warmed_sites=seen,
            triton_cache_dir=cache if self.attention_backend=='triton_fp32' else None,
            first_forward_timing_semantics='Includes device startup and any in-process JIT or persistent-cache loading; not a pure compiler interval.',
            warmup_finished_monotonic_ns=finished,warmup_thread_id=threading.get_native_id())
        return self.initialization

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def encode(self,x):
        if self.initialization and self.initialization['warmup_thread_id']!=threading.get_native_id():
            raise RuntimeError('Inference thread differs from the warmed CUDA/CPU execution thread')
        begin=now()
        batch=torch.from_numpy(x).unsqueeze(0).to(self.device);self.sync(); transfer=now()
        features=self.trunk.fpn(self.trunk.backbone(batch))
        self.sync();backbone=now()
        v=self.head(self.mod.pool_grid_gamma(features.float(),self.gamma))[0]
        self.sync(); head=now()
        v=v.cpu().numpy().copy();end=now()
        if v.shape!=(2048,) or not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v),1,rtol=0,atol=1e-5):
            raise ValueError('Invalid post-head descriptor')
        return v,{'host_to_device_ms':(transfer-begin)/1e6,'backbone_fpn_ms':(backbone-transfer)/1e6,
                  'pool_head_normalization_ms':(head-backbone)/1e6,'device_to_host_ms':(end-head)/1e6}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=('live','replay'),required=True)
    p.add_argument('--attention-backend',choices=('eager','triton_fp32'),default='eager')
    p.add_argument('--frontend',choices=('eventcv','direct_groups'),default='eventcv',
                   help='Construct the model input using EventCV event rows or directly from decoded SDK groups.')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--gallery',type=Path)
    p.add_argument('--wait-seconds',type=int,default=300)
    p.add_argument('--complete-marker',default='complete.json')
    p.add_argument('--max-windows',type=int,default=18000)
    a=p.parse_args(); src=a.input.resolve(); out=a.out.resolve()
    if a.gallery: a.gallery=a.gallery.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise SystemExit('Choose an empty output directory')
    if a.mode=='live' and (src.parent/a.complete_marker).exists():
        raise SystemExit('Capture already complete before live inference start')
    make_surface=represent
    if a.frontend=='direct_groups':
        from direct_groups import initialize, represent_groups
        initialize()
        make_surface=represent_groups
    encoder=Encoder(a.device,attention_backend=a.attention_backend)
    initialization=None
    initialized=threading.Event()
    def initialize_execution_thread():
        nonlocal initialization
        initialization=encoder.warmup()
        if a.device=='cuda':torch.cuda.reset_peak_memory_stats(encoder.device)
    bank_ids,bank=None,None
    if a.gallery:
        with np.load(a.gallery,allow_pickle=False) as f:
            bank_ids=f['ids'].astype(str);bank=f['vectors'].astype(np.float32)
        if bank.shape!=(len(bank_ids),2048) or not len(bank) or len(set(bank_ids))!=len(bank_ids) or not np.allclose(np.linalg.norm(bank,axis=1),1,rtol=0,atol=1e-5):
            raise ValueError('Invalid normalized gallery')
    live=a.mode=='live'; builder=WindowBuilder(); workload=queue.Queue(maxsize=1)
    failure=[]; statuses=Counter(); all_rows=[]; cpu_vectors=[]; valid_ids=[]; stop=object()
    lock=threading.Lock()
    peak_pending_jobs=0;peak_in_flight_jobs=0
    # The descriptor archive is capped by --max-windows along with the event log. For
    # place passes with many stops, use a separate bounded recording per checkpoint.
    with (out/'windows.jsonl').open('x',buffering=1) as log:
        def publish(w,status,info=None,descriptor=None):
            row=dict(id=f'w{w.index:06d}',index=w.index,status=status,
                     evidence_start_ns=w.start,evidence_end_ns=w.end,
                     crossing_host_ready_ns=w.watermark,decoded_group_count=w.count,
                     frame_count=w.nframes,membership_sha256=w.digest.hexdigest(),
                     assembly_active_ms=w.build_ns/1e6,reasons=sorted(w.reasons),**(info or {}))
            begin=now()
            if descriptor is not None:
                row['descriptor_norm']=float(np.linalg.norm(descriptor))
                row['descriptor_sha256']=hashlib.sha256(descriptor.tobytes()).hexdigest()
            with lock:
                if descriptor is not None:
                    cpu_vectors.append(descriptor);valid_ids.append(row['id'])
                # Publication is availability in this process. JSONL writes persist the result.
                row['published_monotonic_ns']=now()
                row['publication_ms']=(row['published_monotonic_ns']-begin)/1e6
                if descriptor is not None:
                    row['service_ms']=(row['published_monotonic_ns']-row['evaluate_start_monotonic_ns'])/1e6
                if live and descriptor is not None:
                    row['host_window_end_to_publication_ms']=(row['published_monotonic_ns']-w.end)/1e6
                    row['host_watermark_to_publication_ms']=(row['published_monotonic_ns']-w.watermark)/1e6
                log.write(json.dumps(row,allow_nan=False)+'\n');statuses[status]+=1
                all_rows.append(row)
        def evaluate(w):
            nonlocal peak_in_flight_jobs
            peak_in_flight_jobs=1
            t=now();info={'queue_wait_ms':(t-w.queued_ns)/1e6,'queued_monotonic_ns':w.queued_ns,
                          'evaluate_start_monotonic_ns':t}
            if w.reasons:publish(w,'excluded',info);return
            start=now()
            x,meta=make_surface(w)
            info['frontend_wall_ms']=(now()-start)/1e6
            info.update(meta)
            if x is None:publish(w,'no_evidence',info);return
            v,cost=encoder.encode(x);info.update(cost);info['inference_thread_id']=threading.get_native_id()
            if bank is not None:
                start=now();scores=bank @ v;i=int(np.argmax(scores));info.update(
                    best_id=str(bank_ids[i]),best_score=float(scores[i]),matching_ms=(now()-start)/1e6)
            else:info['matching_ms']=None
            publish(w,'descriptor',info,v)
        def consume():
            try:
                initialize_execution_thread()
                initialized.set()
                while True:
                    w=workload.get()
                    if w is stop:return
                    evaluate(w)
            except BaseException as e:failure.append(e)
            finally:initialized.set()
        thread=threading.Thread(target=consume,daemon=True)
        if live:
            thread.start()
            if not initialized.wait(timeout=175):
                raise TimeoutError('Consumer warmup did not finish within 175 seconds')
            if failure:raise failure[0]
        else:
            initialize_execution_thread()
        warmed=now()
        ready_tmp=out/'ready.tmp'
        ready_tmp.write_text(json.dumps({'ready_monotonic_ns':warmed,'pid':os.getpid(),'mode':a.mode,
                             'attention_backend':a.attention_backend,'frontend':a.frontend,
                             'initialization':initialization})+'\n')
        ready_tmp.replace(out/'ready.json')
        print(f'WARMED {a.mode} source {src}',flush=True)
        try:
            for frame in records(src,live,a.wait_seconds,a.complete_marker):
                if failure:raise failure[0]
                for w in builder.feed(frame):
                    if w.index>=a.max_windows:raise ValueError('Configured maximum window count exceeded')
                    w.queued_ns=now()
                    if live:
                        # A successful enqueue creates a depth of one, even if the worker
                        # dequeues before the producer can independently sample qsize().
                        peak_pending_jobs=1
                        try:workload.put_nowait(w)
                        except queue.Full:
                            try: old=workload.get_nowait()
                            except queue.Empty:old=None
                            if old is not None:publish(old,'coalesced')
                            workload.put_nowait(w)
                    else:evaluate(w)
            if builder.cur is not None and builder.prev.ready>=builder.cur.start:
                builder.cur.reasons.add('no_end_watermark')
                publish(builder.cur,'incomplete_last_window')
        finally:
            if live:
                while thread.is_alive():
                    try:workload.put(stop,timeout=.1);break
                    except queue.Full:pass
                thread.join()
        if failure:raise failure[0]
    encoder.close()
    ids=np.array(valid_ids,dtype=str)
    vec=np.stack(cpu_vectors) if cpu_vectors else np.empty((0,2048),dtype=np.float32)
    np.savez(out/'descriptors.npz',ids=ids,vectors=vec,attention_backend=np.array(a.attention_backend),
             frontend=np.array(a.frontend))
    summaries={}
    for key in ('assembly_active_ms','queue_wait_ms','frontend_wall_ms','expansion_ms','representation_ms','host_to_device_ms',
                'backbone_fpn_ms','pool_head_normalization_ms','device_to_host_ms','matching_ms','publication_ms',
                'host_window_end_to_publication_ms','host_watermark_to_publication_ms','service_ms'):
        values=[r[key] for r in all_rows if r['status']=='descriptor' and r.get(key) is not None]
        summaries[key]=({'n':len(values),'mean':float(np.mean(values)),'p50':float(np.median(values)),
                         'p95':float(np.percentile(values,95))} if values else None)
    duration=(builder.prev.ready-builder.origin)/1e9 if builder.prev is not None else 0
    desc_rows=[r for r in all_rows if r['status']=='descriptor']
    cutoff=max((r['published_monotonic_ns'] for r in desc_rows), default=None)
    live_duration=((max(builder.prev.ready,cutoff)-builder.origin)/1e9
                   if live and cutoff is not None else None)
    meta=dict(mode=a.mode,device=a.device,attention_backend=a.attention_backend,frontend=a.frontend,
              initialization=initialization,
              queue_metrics=dict(pending_capacity=1 if live else 0,peak_pending_jobs=peak_pending_jobs,
                                 peak_in_flight_jobs=peak_in_flight_jobs,coalesced=statuses.get('coalesced',0)),
              inference_thread_ids=sorted({r['inference_thread_id'] for r in all_rows if 'inference_thread_id' in r}),
              memory_bytes=dict(process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                cuda_peak_allocated_after_warmup=torch.cuda.max_memory_allocated(encoder.device) if a.device=='cuda' else None,
                                cuda_peak_reserved_after_warmup=torch.cuda.max_memory_reserved(encoder.device) if a.device=='cuda' else None),
              input=str(src),input_sha256=sha(src),record_stream_sha256=builder.stream_hash.hexdigest(),
              origin_ns=builder.origin,window_ns=WINDOW_NS,stride_ns=STRIDE_NS,warmup_completed_ns=warmed,
              last_host_frame_ready_ns=builder.prev.ready if builder.prev else None,source_duration_s=duration,
              output_span_including_drain_s=live_duration,
              completed_per_second_including_drain=(len(desc_rows)/live_duration if live_duration else None),
              direct_live_descriptors_published_before_final_frame=(sum(r['published_monotonic_ns']<=builder.prev.ready for r in desc_rows) if live and builder.prev else None),
              clock='recorded SDK decoded-frame availability in host CLOCK_MONOTONIC nanoseconds; same timestamp for all events in a frame',
              window_policy='half-open [first_frame+i*100ms,+50ms); close at next frame watermark; last incomplete is excluded',
              queue_policy='single in-flight and one latest pending' if live else 'unpaced deterministic replay of recorded host arrival times; all complete windows processed in order',
              completion_counts=dict(statuses),stream_counts=dict(builder.stats),stage_ms=summaries,
              descriptor_stage='l2_normalized_post_residual_head',metric='normalized_inner_product_descending',
              sensor_to_result_latency=None,gallery=str(a.gallery) if bank is not None else None,
              gallery_sha256=sha(a.gallery) if bank is not None else None,
              eventgem_head_sha256=sha(CHECKPOINT),backbone_sha256=sha(SUPER/'saved_models/super_event_weights.pth'),
              representation='SDK groups in decoder order; ON=1 OFF=0; x and y floor divided by 3. MCTS 50 ms on 320x240 after per-window 3-sigma hot pixel filter, ten FP32 channels.',
              descriptor_file_sha256=sha(out/'descriptors.npz'))
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(json.dumps(meta['completion_counts']), flush=True)

if __name__=='__main__': main()

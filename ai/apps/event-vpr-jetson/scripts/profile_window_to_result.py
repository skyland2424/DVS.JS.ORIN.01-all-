"""Time serialized, warm file-backed query replay to in-process publication on the Jetson."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns as clock
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from run_upstream_parity import UPSTREAM, SUPER, ROOT, import_extractor, local_head
from evaluate_route import independent_inputs

OUT=ROOT/'results/controlled_validation'
LOCAL=ROOT/'results/geometric_verification'
DATA=ROOT/'data/route_eval'
def read(p): return json.loads(p.read_text())
def summary(values):
    return dict(mean_ms=float(np.mean(values)),**dict(zip(('p50_ms','p95_ms','p99_ms'),
                                            map(float,np.percentile(values,[50,95,99])))))

def main():
    os.chdir(UPSTREAM)
    sys.path[:0]=[str(UPSTREAM),str(SUPER)]
    mod=import_extractor()
    if not torch.cuda.is_available(): raise RuntimeError('Jetson GPU required')
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.backends.cudnn.allow_tf32=False
    m=mod.EventGeM(SimpleNamespace())
    trunk,cfg=m.build_superevent_model(SUPER/'config/super_event.yaml',SUPER/'saved_models/super_event_weights.pth',m.device)
    with patch.object(mod,'hf_hub_download',local_head): head,gamma=m.load_head(m.device)
    mod.cv2.setNumThreads(1)
    store_path=str(LOCAL/'brisbane_event_sunset2_kps.pt')
    opened=mod.open_keypoint_bank(store_path)
    local_ids=read(LOCAL/'extraction.json')['ids']['sunset2']
    geotruth={r['id']:r['geometric_top1_id'] for r in read(LOCAL/'verification.json')['per_query']}
    output={}
    for dataset,verified,backend in [('route_eval',False,'blas'),('route_eval',False,'gpu'),
                                    ('route_eval',True,'gpu'),('route_dense',False,'blas'),('route_dense',False,'gpu')]:
        selection=read(ROOT/'data'/dataset/'selection.json')
        refs,qs=independent_inputs(selection,'sunset2','morning')
        refids=[r['id'] for r in refs]
        if verified and (refids != local_ids or len(opened[0])!=len(refs)):
            raise ValueError('Local feature bank order differs')
        with np.load(ROOT/'results'/dataset/'post_head.npz') as archive:
            available=dict(zip(archive['ids'].tolist(),archive['vectors']))
            cpu_bank=np.stack([available[i] for i in refids])
            bank=torch.from_numpy(cpu_bank).cuda()
        exact_by_id={q['id']:q['ranked'][0]['id'] for q in read(ROOT/'results'/dataset/'evaluation.json')['per_query']}
        rows=[]
        nt=read(OUT/f'search_{len(refs)}.json')['blas_threads'] if backend=='blas' else 1
        with torch.inference_mode(), mod.threadpool_limits(limits=nt, user_api='blas'):
            for j,window in enumerate(qs[:4]+qs):
                qid=window['id']
                t0=clock()
                clip=mod.EventGeMMCTS(str(DATA/'windows'/(qid+'.hdf5')),cfg,offset=window['start_us']/1000.,
                                      dt_ms=50,max_window_ms=50)
                surface=clip[0]
                t1=clock()
                features=trunk.fpn(trunk.backbone(surface[None].to(m.device)))
                desc=head(mod.pool_grid_gamma(features.float(),gamma))[0]
                local=None
                if verified:
                    _,prob=trunk.detector(features)
                    _,desc_map=trunk.descriptor(features)
                    kpts,_=mod.fast_nms(prob,cfg,top_k=clip.get_topk())
                    pts=kpts[0][:clip.get_topk()].float()
                    if len(pts)>=4:
                        vecs=m.sample_descriptors_at_kpts(pts,desc_map,clip.Hc,clip.Wc)
                        ot,ol,_,_=clip.get_offsets()
                        xy=torch.stack([pts[:,1]+ol,pts[:,0]+ot],dim=1)
                        local={'desc':np.ascontiguousarray(vecs.cpu().numpy()),'kpts':xy.cpu().numpy()}
                torch.cuda.synchronize()
                t2=clock()
                if backend=='blas':
                    scores_np=cpu_bank @ desc.cpu().numpy()
                    idx=int(scores_np.argmax())
                    score=float(scores_np[idx])
                elif verified:
                    distances=1-torch.mv(bank,desc).cpu().numpy()
                else:
                    best=torch.mv(bank,desc).max(dim=0)
                    idx=int(best.indices.item())
                    score=float(best.values.item())
                t3=clock()
                if verified:
                    _,rescored=mod.process_single_query(j,distances,50,local,store_path,5.,.05,match_filter='mutual')
                    idx=int(np.argsort(1-rescored)[-1])
                    score=float(1-rescored[idx])
                published={'id':qid,'match':refids[idx],'score':score}
                t4=clock()
                if j>=4:
                    rows.append(dict(**published,prepare=(t1-t0)/1e6,encode=(t2-t1)/1e6,
                                     search=(t3-t2)/1e6,verify_publish=(t4-t3)/1e6,total=(t4-t0)/1e6))
        expected=geotruth if verified else exact_by_id
        label=dataset+('_verified_' if verified else '_global_')+backend
        metrics={s:summary([row[s] for row in rows]) for s in ('prepare','encode','search','verify_publish','total')}
        output[label]=dict(metrics=metrics,registered_winner_agreement=sum(v['match']==expected[v['id']] for v in rows),
             hit_count=sum(v['match'] in w['positive_ids'] for v,w in zip(rows,qs)), rows=rows)
        print(label,metrics,output[label]['registered_winner_agreement'],flush=True)
    (OUT/'window_to_result.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__': main()

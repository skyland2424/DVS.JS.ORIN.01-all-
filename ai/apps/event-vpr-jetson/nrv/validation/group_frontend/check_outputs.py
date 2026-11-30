"""Check production strict FP32 GPU post-head and full-rank equivalence after CPU tensor validation."""
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
NRV=HERE.parents[1]
ROOT=NRV.parent
def read(p): return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(cond,reason):
    if not cond:raise ValueError(reason)


def main():
    spec=read(HERE/'contract.json'); num=spec['numerical']
    parity=read(HERE/'oracle.json');check(parity['status']=='PASS' and parity['contract_sha256']==sha(HERE/'contract.json'),'Tensor gate missing')
    gallery=NRV/'validation/recording_readiness/smoke_gallery'
    query_raw=sha(NRV/'data/functional/payload.raw')
    ref_raw=sha(NRV/'validation/recording_readiness/operational_smoke/checkpoint-01/payload.raw')
    gallery_meta=read(gallery/'gallery.json')
    check(gallery_meta['raw_sha256']==[ref_raw] and ref_raw!=query_raw,'Self-match or wrong reference')
    check(gallery_meta['descriptor_sha256']==sha(gallery/'descriptors.npz')==spec['gallery_sha256'],'Wrong gallery')
    with np.load(gallery/'descriptors.npz',allow_pickle=False) as g:
        bank=g['vectors'];refids=g['ids'].astype(str)
    known={w['id']:w for w in parity['captures']['functional']['windows']}
    actual=[ident for ident in known if known[ident]['status']=='descriptor']
    X={}; logs={}; states={}
    for name in ('eventcv','direct_groups'):
        base=HERE/name;state=read(base/'run.json')
        states[name]=state
        check(state['frontend']==name and state['attention_backend']=='triton_fp32','Changed inference or frontend')
        check(state['input_sha256']==spec['captures']['functional']['source_sha256'] and
              state['gallery_sha256']==spec['gallery_sha256'],'Source hashes differ')
        log={r['id']:r for row in (base/'windows.jsonl').read_text().splitlines() if (r:=json.loads(row))}
        logs[name]=log
        check(set(log)==set(known),'Window ledger differs')
        for ident,r in log.items():
            prev=known[ident]
            check(r['status']==prev['status'] and r['reasons']==prev['reasons'],'Window disposition differs')
            check(r.get('tensor_sha256')==prev.get('tensor_sha256') and r.get('events_sha256')==prev.get('row_hash'),'Tensor or event hash differs')
        with np.load(base/'descriptors.npz',allow_pickle=False) as f:
            check(str(f['frontend'])==name and str(f['attention_backend'])=='triton_fp32','Output provenance differs')
            check(f['ids'].tolist()==actual,'Valid output IDs differ')
            X[name]=f['vectors'].copy()
        check(X[name].shape==(len(actual),2048) and X[name].dtype==np.float32,'Wrong descriptor layout')
    compare={}
    with np.load(NRV/'validation/physical_backend_comparison/triton_fp32/descriptors.npz',allow_pickle=False) as f:
        check(f['ids'].tolist()==actual,'Saved strict validation ID mismatch')
        previous=f['vectors']
    with threadpool_limits(1,user_api='blas'):
        for i,ident in enumerate(actual):
            a,b=X['eventcv'][i],X['direct_groups'][i]
            x,y=a.astype(float),b.astype(float)
            na,nb=np.linalg.norm(x),np.linalg.norm(y)
            cos=float((x@y)/(na*nb));d=np.abs(x-y)
            v=bool(np.all(d<=num['descriptor_atol']+num['descriptor_rtol']*np.abs(x))
                   and abs(na-1.)<=num['unit_norm_atol'] and abs(nb-1.)<=num['unit_norm_atol'] and cos>=num['min_cosine'])
            sa,sb=bank@a,bank@b;oa,ob=np.argsort(-sa,kind='stable'),np.argsort(-sb,kind='stable')
            for name,scores,order in [('eventcv',sa,oa),('direct_groups',sb,ob)]:
                check(str(refids[order[0]])==logs[name][ident]['best_id'] and abs(float(scores[order[0]])-logs[name][ident]['best_score'])<=num['score_max_abs'],'Independent matcher disagrees with logged winner')
                check(hashlib.sha256(X[name][i].tobytes()).hexdigest()==logs[name][ident]['descriptor_sha256'],'Saved descriptor fingerprint disagrees with log')
            compare[ident]=dict(passed=bool(v and np.max(np.abs(sa-sb))<=num['score_max_abs'] and oa[0]==ob[0]),
                descriptor_max_absolute=float(d.max()),descriptor_cosine=cos,descriptor_bitwise_equal=np.array_equal(a,b),
                baseline_matches_historical_strict_bitwise=np.array_equal(a,previous[i]),
                eventcv_scores=sa.tolist(),direct_scores=sb.tolist(),score_max_abs=float(np.max(np.abs(sa-sb))),
                eventcv_ranking=refids[oa].tolist(),direct_ranking=refids[ob].tolist(),full_ranking_equal=np.array_equal(oa,ob),
                exact_ties_eventcv=int(np.sum(sa[oa[:-1]]==sa[oa[1:]])),exact_ties_direct=int(np.sum(sb[ob[:-1]]==sb[ob[1:]])),
                margin_eager=float(sa[oa[0]]-sa[oa[1]]))
    for key in ('eventgem_head_sha256','backbone_sha256','origin_ns','window_ns','stride_ns','gallery_sha256','stream_counts'):
        check(states['eventcv'][key]==states['direct_groups'][key],key)
    outcome='PASS' if all(w['passed'] for w in compare.values()) else 'FAIL'
    doc=dict(status=outcome,input_sha256=states['eventcv']['input_sha256'],query_raw_sha256=query_raw,
             gallery_raw_sha256=ref_raw,weights_and_inputs_match=True,agreement=compare,
             descriptor_max_absolute=max(v['descriptor_max_absolute'] for v in compare.values()),
             descriptor_min_cosine=min(v['descriptor_cosine'] for v in compare.values()),
             descriptor_bitwise_equal_count=sum(v['descriptor_bitwise_equal'] for v in compare.values()),
             max_score_difference=max(v['score_max_abs'] for v in compare.values()),
             full_ranking_equal_count=sum(v['full_ranking_equal'] for v in compare.values()),
             all_expanded_semantics_and_tensors_agree=True,recognition_accuracy=None,
             note='Separate physical recordings, five reference rows from a single checkpoint label, no independent query place labels.')
    (HERE/'output_parity.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(outcome,doc['descriptor_max_absolute'],doc['max_score_difference'],doc['full_ranking_equal_count'])
    if outcome!='PASS':raise SystemExit(1)

if __name__=='__main__':main()

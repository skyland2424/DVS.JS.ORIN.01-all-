"""Run frozen, batch-one FP32 parity checks on genuine Brisbane windows."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common import (ARCHIVE, ROOT, RESULTS, SELECTION, WINDOWS, attention_modules,
                    encode, load_model, load_surface, rows_and_surfaces, sha)
from variants import patched, core, qkv_from

HERE = Path(__file__).resolve().parent
CONTRACT = HERE/'validation_contract.json'


def numeric(reference, candidate, atol, rtol):
    if reference.shape!=candidate.shape: raise ValueError('Mismatched tensor shapes')
    a=reference.astype(np.float64); b=candidate.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite value')
    diff=np.abs(a-b)
    bad=diff>atol+rtol*np.abs(a)
    return dict(elements=int(a.size),max_abs=float(np.max(diff)),mean_abs=float(np.mean(diff)),
                relative_l2=float(np.sqrt(np.sum(diff*diff)/max(1e-300,np.sum(a*a)))),
                violations=int(bad.sum()),exact=bool(np.array_equal(reference,candidate)))


def captures(model, head, gamma, src, surface, modules):
    saved={}
    def take(name):
        def hook(_, args, output):
            if name in saved:raise ValueError(f'Repeated eager path {name}')
            saved[name]=(args[0].detach().clone(),output.detach().clone())
        return hook
    with ExitStack() as stack:
        for name,m in modules:
            stack.callback(m.register_forward_hook(take(name)).remove)
        with patched(model,'eager'):
            encode(src,model,head,gamma,surface.cuda())
    if set(saved)!=set(dict(modules)):raise ValueError('Incomplete eager anchor capture')
    return saved


def layers(variant,model,head,gamma,src,settings,spec):
    results=[]
    mods=attention_modules(model)
    expected={tuple(s) for s in spec['geometry']['QKV_per_partition_b_h_n_d']}
    for ident,surface in rows_and_surfaces(settings,src,number=5):
        saved=captures(model,head,gamma,src,surface,mods)
        geometries=set()
        with patched(model,variant):
            for name,module in mods:
                x,explicit=saved[name]
                q,k,v=qkv_from(module,x)
                geom=tuple(q.shape)
                geom_kind='window' if 'att_window.' in name else 'grid' if 'att_grid.' in name else None
                if geom_kind is None or geom not in expected:raise ValueError((name,geom))
                geometries.add((geom_kind,geom))
                eager_output=core(q,k,v,module.scale,'eager')
                candidate_output=core(q,k,v,module.scale,variant)
                a=eager_output.cpu().numpy()
                b=candidate_output.cpu().numpy()
                stride_match=(eager_output.stride()==candidate_output.stride())
                if variant in ('sdpa_matched','triton_fp32','sdpa_math') and not stride_match:raise ValueError('Primary failed FP32 core stride parity')
                native_bits=(torch.equal(candidate_output,core(q,k,v,module.scale,'sdpa_auto'))
                             if variant=='sdpa_matched' else None)
                t=(spec['layer_elementwise_atol'],spec['layer_elementwise_rtol'])
                co=numeric(a,b,*t);mo=numeric(explicit.cpu().numpy(),module(x).cpu().numpy(),*t)
                results.append(dict(query=ident,module=name,partition=geom_kind,qkv_shape=list(geom),
                    qkv_stride=list(q.stride()),input_shape=list(x.shape),core=co,projected=mo,
                    eager_core_return_stride=list(eager_output.stride()),candidate_core_return_stride=list(candidate_output.stride()),
                    equal_core_strides=stride_match, postcopy_bitwise_equal_native_sdpa=native_bits,
                    passed=all(z['violations']==0 and z['relative_l2']<=spec['layer_relative_l2_max'] for z in (co,mo))))
        assert geometries=={(k,s) for k in ('window','grid') for s in expected}
    return results


def retrieval(vectors, windows):
    ids=np.array([w['id'] for w in windows])
    ref_idx=[i for i,w in enumerate(windows) if w['role']=='reference']
    q_idx=[i for i,w in enumerate(windows) if w['role']=='query']
    refids=ids[ref_idx]
    bank=np.ascontiguousarray(vectors[ref_idx])
    scores=np.stack([bank @ q for q in vectors[q_idx]])
    order=np.argsort(-scores,axis=1,kind='stable')
    hit={}
    for k in (1,5,10,50):
        hit[k]=np.array([bool(set(refids[top[:k]]) & set(windows[i]['positive_ids']))
                         for i,top in zip(q_idx,order,strict=True)])
    return ids[q_idx],refids,scores,order,hit


def check_retrieval(reference,candidate,windows,spec):
    qids,rids,sa,ra,ha=retrieval(reference,windows)
    _,_,sb,rb,hb=retrieval(candidate,windows)
    rows=[]
    for qi,qid in enumerate(qids):
        a,b=ra[qi],rb[qi]; x,y=sa[qi],sb[qi]
        aset,bset=set(a[:50]),set(b[:50])
        d=np.abs(x.astype(float)-y.astype(float))
        moved=np.flatnonzero(a!=b)
        flip_rows=[dict(rank=int(rank+1),reference_id=str(rids[a[rank]]),candidate_id=str(rids[b[rank]]),
                        reference_score_of_reference_id=float(x[a[rank]]),reference_score_of_candidate_id=float(x[b[rank]]),
                        candidate_score_of_reference_id=float(y[a[rank]]),candidate_score_of_candidate_id=float(y[b[rank]]))
                   for rank in moved]
        rows.append(dict(id=str(qid),changed_ranks=flip_rows,top1_same=bool(a[0]==b[0]),top50_set_same=aset==bset,
                         top50_order_same=bool(np.array_equal(a[:50],b[:50])),
                         full_order_same=bool(np.array_equal(a,b)),top50_intersection=len(aset&bset),
                         max_abs_score_error=float(np.max(d)),
                         eager_top1=str(rids[a[0]]),candidate_top1=str(rids[b[0]]),
                         eager_top1_margin=float(x[a[0]]-x[a[1]]),eager_top50_margin=float(x[a[49]]-x[a[50]]),
                         eager_exact_ties_in_gallery=int(np.sum(x[a[:-1]]==x[a[1:]])),
                         candidate_exact_ties_in_gallery=int(np.sum(y[b[:-1]]==y[b[1:]])),
                         eager_exact_tie_across_top50=bool(x[a[49]]==x[a[50]]),
                         candidate_exact_tie_across_top50=bool(y[b[49]]==y[b[50]]),
                         symmetric_difference_ids=[str(rids[j]) for j in sorted(aset^bset)]))
    metrics={f'R@{k}':dict(reference_hits=int(ha[k].sum()),candidate_hits=int(hb[k].sum()),eligible=len(qids),
                            changed_query_ids=qids[ha[k]!=hb[k]].tolist()) for k in ha}
    counts={k:sum(r[k] for r in rows) for k in ('top1_same','top50_set_same','top50_order_same','full_order_same')}
    all_scores=numeric(sa,sb,spec['all_gallery_scores_max_abs_error'],0)
    return dict(queries=len(qids),gallery=len(rids),comparisons=counts,scores=all_scores,recall=metrics,
                top50_set_changed=[r['id'] for r in rows if not r['top50_set_same']],
                top50_order_changed=[r['id'] for r in rows if not r['top50_order_same']],
                exact_ties_reference_total=sum(r['eager_exact_ties_in_gallery'] for r in rows),
                exact_ties_candidate_total=sum(r['candidate_exact_ties_in_gallery'] for r in rows),
                rows=rows,
                acceptance=counts['top1_same']==len(qids) and all(v['reference_hits']==v['candidate_hits'] for v in metrics.values())
                    and all_scores['violations']==0)


def descriptors(reference,candidate,spec):
    m=numeric(reference,candidate,spec['descriptor_elementwise_atol'],spec['descriptor_elementwise_rtol'])
    a,b=reference.astype(float),candidate.astype(float)
    na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
    m.update(max_reference_norm_error=float(np.abs(na-1).max()),max_candidate_norm_error=float(np.abs(nb-1).max()),
             min_cosine=float(np.min(np.sum(a*b,axis=1)/(na*nb))),
             max_row_l2=float(np.linalg.norm(a-b,axis=1).max()))
    m['passed']=m['violations']==0 and m['min_cosine']>=spec['descriptor_cosine_min'] and max(
        m['max_reference_norm_error'],m['max_candidate_norm_error'])<=spec['descriptor_unit_norm_atol']
    return m


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variants',nargs='+',default=['sdpa_auto'])
    ap.add_argument('--reuse-b1-eager',type=Path,help='Previously emitted sdpa_auto_vectors.npz from identical frozen validation run')
    args=ap.parse_args()
    if len(set(args.variants))!=len(args.variants) or 'eager' in args.variants:raise ValueError('Choose distinct candidate variants')
    variants=([] if args.reuse_b1_eager else ['eager'])+args.variants
    spec=json.loads(CONTRACT.read_text()); baseline=json.loads((ARCHIVE.with_suffix('.json')).read_text())
    if sha(SELECTION)!=baseline['selection_sha256'] or sha(ARCHIVE)!=baseline['archive_sha256']:raise ValueError('Frozen archive or selection changed')
    bundle=json.loads((WINDOWS/'range-manifest.json').read_text());inventory={w['id']:w for w in bundle['windows']}
    if sha(WINDOWS/'range-manifest.json')!=baseline['acquisition_manifest_sha256']:raise ValueError('Frozen clips change')
    windows=json.loads(SELECTION.read_text())['windows']
    ids=[w['id'] for w in windows]
    with np.load(ARCHIVE,allow_pickle=False) as f:
        if f['ids'].tolist()!=ids: raise ValueError('Frozen index order differs')
        archive=f['vectors']
    src,model,settings,head,gamma=load_model()
    reports={}
    for name in args.variants:
        print(f'Checking six attention module pairs on five real input windows: {name}',flush=True)
        reports[name]=layers(name,model,head,gamma,src,settings,spec)
    previous=None
    if args.reuse_b1_eager:
        with np.load(args.reuse_b1_eager,allow_pickle=False) as f:
            if f['ids'].tolist()!=ids or str(f['selection_sha256'])!=sha(SELECTION) or str(f['contract_sha256'])!=sha(CONTRACT):
                raise ValueError('Different baseline B1 validation inputs')
            previous=(f['eager'].copy(), f['candidate'].copy())
    vectors={k:[] for k in variants}
    print(f'Exporting {len(ids)} matched post-head descriptors per variant',flush=True)
    for i,w in enumerate(windows):
        path=WINDOWS/(w['id']+'.hdf5')
        if sha(path)!=inventory[w['id']]['hdf5_sha256']:raise ValueError(path)
        x=load_surface(w,path,settings,src).unsqueeze(0).contiguous().cuda()
        for variant in variants:
            with patched(model,variant):
                d=encode(src,model,head,gamma,x)[0].cpu().numpy()
            vectors[variant].append(d)
        if (i+1)%100==0:print(i+1,flush=True)
    for v in variants:vectors[v]=np.stack(vectors[v])
    if previous is not None:vectors['eager']=previous[0]
    output=RESULTS/'parity';output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1,user_api='blas'):
        for v in args.variants:
            report=dict(contract_file=str(CONTRACT),contract_sha256=sha(CONTRACT),selection_sha256=sha(SELECTION),
                        existing_archive_sha256=sha(ARCHIVE),baseline='upstream eager FP32 B=1',candidate=v,
                        layer_comparisons=reports[v],descriptors_b1=descriptors(vectors['eager'],vectors[v],spec),
                        retrieval_b1=check_retrieval(vectors['eager'],vectors[v],windows,spec),
                        archived_b4_vs_eager_b1=dict(descriptors=descriptors(archive,vectors['eager'],spec),
                            retrieval=check_retrieval(archive,vectors['eager'],windows,spec)),
                        archived_b4_vs_candidate_b1=dict(descriptors=descriptors(archive,vectors[v],spec),
                            retrieval=check_retrieval(archive,vectors[v],windows,spec)))
            observed=json.loads((ARCHIVE.parent/'evaluation.json').read_text())['per_query']
            earlier={r['id']:r['ranked'][0]['id'] for r in observed}
            report['archived_retrieval_recompute_agrees_with_recorded_top1']=all(
                r['eager_top1']==earlier[r['id']] for r in report['archived_b4_vs_eager_b1']['retrieval']['rows'])
            if previous is not None:
                report['reused_b1_explicit_vector_archive']=dict(path=str(args.reuse_b1_eager),sha256=sha(args.reuse_b1_eager))
                report['native_sdpa_vs_candidate_post_head']=descriptors(previous[1],vectors[v],spec)
                report['native_sdpa_vs_candidate_retrieval']=check_retrieval(previous[1],vectors[v],windows,spec)
            report['passed']=all(row['passed'] for row in reports[v]) and report['descriptors_b1']['passed'] and report['retrieval_b1']['acceptance']
            (output/(v+'.json')).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
            np.savez(output/(v+'_vectors.npz'),ids=np.array(ids),eager=vectors['eager'],candidate=vectors[v],
                     selection_sha256=sha(SELECTION),contract_sha256=sha(CONTRACT))
            print(v,report['passed'],report['descriptors_b1'],report['retrieval_b1']['comparisons'],flush=True)


if __name__=='__main__': main()

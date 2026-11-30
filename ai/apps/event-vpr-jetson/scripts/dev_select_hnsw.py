"""Select HNSW effort from gallery-only blocked holdout, then score the frozen policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/controlled_validation'
sys.path.insert(0,str(ROOT/'env/vector_search'))
import faiss

POLICY = {
    'k1_ef':[1,2,4,8,12,16,24,32,48,64,96,128,192,256],
    'k50_ef':[50,56,64,80,96,128,192,256],
    'k1_threshold':0.99,'k50_top1_threshold':0.99,'k50_overlap_threshold':0.99,
    'folds':10,'fold_construction':'numpy.array_split of Sunset2 reference IDs sorted chronologically; hold out one complete segment at a time',
    'M':24,'efConstruction':160,'threads':1,
    'choice':'lowest enumerated ef meeting aggregate development criteria for each N and k; no fallback',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record, freeze=False):
    text=json.dumps(record,indent=2,allow_nan=False)+'\n'
    if freeze and path.exists() and path.read_text()!=text:
        raise RuntimeError(f'Conflicting frozen configuration at {path}')
    path.write_text(text)


def inputs(size, with_queries):
    run={311:'route_eval',621:'route_dense'}[size]
    selection=ROOT/'data'/run/'selection.json'
    archive=ROOT/'results'/run/'post_head.npz'
    windows=json.loads(selection.read_text())['windows']
    gallery=sorted([w for w in windows if w['role']=='reference'],key=lambda w:w['id'])
    # During development, only reference rows are extracted and used.
    query=sorted([w for w in windows if w['role']=='query'],key=lambda w:w['start_us']) if with_queries else []
    with np.load(archive,allow_pickle=False) as f:
        ids={s:i for i,s in enumerate(f['ids'].tolist())}
        assert f['selection_sha256'].item()==digest(selection)
        all_rows=f['vectors']
        bank=all_rows[[ids[w['id']] for w in gallery]].copy()
        queries=all_rows[[ids[w['id']] for w in query]].copy() if with_queries else None
    if bank.shape!=(size,2048): raise ValueError('Invalid gallery shape')
    return gallery,bank,query,queries,{'archive_sha256':digest(archive),'selection_sha256':digest(selection)}


def make_index(bank):
    index=faiss.IndexHNSWFlat(bank.shape[1],POLICY['M'],faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction=POLICY['efConstruction']
    index.add(bank)
    return index


def exact_order(bank,qs):
    return np.argsort(-(qs.astype('d') @ bank.astype('d').T),axis=1,kind='stable')


def develop(size):
    gallery,bank,_,_,sources=inputs(size,False)
    chronological=sorted(range(size),key=lambda i:gallery[i]['start_us'])
    summaries=[]
    totals={}
    for fold,held in enumerate(np.array_split(chronological,POLICY['folds'])):
        train=np.delete(np.arange(size),held)
        train_bank=bank[train]
        dev=bank[held]
        index=make_index(train_bank)
        exact=exact_order(train_bank,dev)
        per_fold={}
        for k in (1,50):
            for ef in POLICY[f'k{k}_ef']:
                index.hnsw.efSearch=ef
                # Use singleton calls, as in the target search regime.
                ids=np.stack([index.search(q[None,:],k)[1][0] for q in dev])
                if ids.min()<0 or ids.max()>=len(train_bank): raise ValueError('Unfilled result')
                top1=int((ids[:,0]==exact[:,0]).sum())
                n_overlap=sum(len(set(a).intersection(b[:k])) for a,b in zip(ids,exact))
                key=f'{k}/{ef}'
                per_fold[key]={'exact_top1_hits':top1,'exact_topk_neighbors':n_overlap}
                prev=totals.setdefault(key,[0,0]);prev[0]+=top1;prev[1]+=n_overlap
        summaries.append({'fold':fold,'gallery_n':len(train),'dev_ids':[gallery[i]['id'] for i in held],'performance':per_fold})
    grids={};chosen={}
    for k in (1,50):
        scores=[]
        for ef in POLICY[f'k{k}_ef']:
            h,n=totals[f'{k}/{ef}']
            top1=h/size; overlap=n/(k*size)
            row={'ef':ef,'exact_top1_hits':h,'top1_agreement':top1,'neighbor_overlap':overlap}
            scores.append(row)
            if str(k) not in chosen and top1>=POLICY['k1_threshold'] and (k==1 or overlap>=POLICY['k50_overlap_threshold']):
                chosen[str(k)]=ef
        grids[k]=scores
    if len(chosen)!=2: raise RuntimeError(f'No qualifying development configuration for {size}: {grids}')
    return dict(sources=sources,selected=chosen,development_probes=size,grid=grids,fold_details=summaries)


def run_test(size,selection,seed):
    gallery,bank,query,probes,sources=inputs(size,True)
    if sources!=selection['sources']:raise ValueError('Development sources have changed')
    exact=exact_order(bank,probes)
    gids=np.asarray([w['id'] for w in gallery])
    labels=[set(w['positive_ids']) for w in query]
    index=make_index(bank)
    outputs={}
    rng=np.random.default_rng(seed)
    for k in (1,50):
        index.hnsw.efSearch=selection['selected'][str(k)]
        for q in bank[np.linspace(0,len(bank)-1,12,dtype=int)]:
            index.search(q[None,:],k)
        results=np.stack([index.search(q[None,:],k)[1][0] for q in probes])
        if results.min()<0 or results.max()>=size: raise ValueError('Unfilled result')
        durations=[]; repeats_means=[]
        for _ in range(5):
            trial=[]
            for j in rng.permutation(len(probes)):
                q=probes[j][None,:]
                begin=perf_counter_ns()
                scores,ids=index.search(q,k)
                trial.append((perf_counter_ns()-begin)/1000.)
            durations.extend(trial);repeats_means.append(float(np.mean(trial)))
        output=dict(ef=index.hnsw.efSearch,morning_query_count=len(query),timed_calls=len(durations),
            mean_us=float(np.mean(durations)),p50_us=float(np.median(durations)),
            p95_us=float(np.percentile(durations,95)),p99_us=float(np.percentile(durations,99)),
            trial_means_us=repeats_means, exact_top1_hits=int((results[:,0]==exact[:,0]).sum()),
            exact_topk_overlap=float(np.mean([len(set(a).intersection(b[:k]))/k for a,b in zip(results,exact)])),
            place_hits={d:sum(any(i in labels[j] for i in gids[row[:d]]) for j,row in enumerate(results))
                        for d in (1,5,10,50) if d<=k},
            query_ids=[w['id'] for w in query], ranked_gallery_ids=gids[results].tolist())
        outputs[k]=output
    return outputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['develop','test'])
    args=ap.parse_args();faiss.omp_set_num_threads(1)
    policy_file=OUT/'hnsw_gallery_dev_policy.json';freeze=OUT/'hnsw_gallery_dev_selection.json'
    if args.action=='develop':
        write(policy_file,POLICY,True)
        result={str(n):develop(n) for n in (311,621)}
        write(freeze,{'policy_sha256':digest(policy_file),'results':result},True)
        for n in result: print(n,result[n]['selected'],flush=True)
    else:
        frozen=json.loads(freeze.read_text())
        if json.loads(policy_file.read_text())!=POLICY or frozen['policy_sha256']!=digest(policy_file): raise ValueError('Development policy changed')
        out={'dev_selection_sha256':digest(freeze),'test':'Morning quality scored once with frozen choices; latency repeats use same fixed settings',
             'timing_boundary':'host-resident query (1,D) ready; Python Faiss search returns CPU arrays of scores and IDs',
             'repeats':5,'order_seed':20261128,'threads':1,'faiss':faiss.__version__,'simd':faiss.get_compile_options(),
             'host':platform.node(),'affinity':sorted(os.sched_getaffinity(0)),'power_mode':subprocess.getoutput('nvpmodel -q'),
             'results':{str(n):run_test(n,frozen['results'][str(n)],20261128) for n in (311,621)}}
        write(OUT/'hnsw_gallery_dev_morning.json',out)
        for n,row in out['results'].items():
            for k,r in row.items():
                print(n,k,r['ef'],r['mean_us'],r['p95_us'],r['exact_top1_hits'],r['exact_topk_overlap'],r['place_hits'])
if __name__=='__main__':
    main()

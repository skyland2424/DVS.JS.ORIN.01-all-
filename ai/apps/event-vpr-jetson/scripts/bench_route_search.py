"""Singleton exact and indexed retrieval on one frozen selection, including host-visible top-k."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from evaluate_route import independent_inputs, load_vectors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'env/vector_search'))
import faiss

def stats(v):
    return dict(mean_us=float(np.mean(v)), **dict(zip(('p50_us','p95_us','p99_us'),
                map(float,np.percentile(v,[50,95,99])))))

def cpu_numpy(bank, query, k):
    scores=bank @ query
    if k==1:
        ids=np.array([scores.argmax()])
    else:
        ids=np.argpartition(scores,-k)[-k:]
        ids=ids[np.argsort(-scores[ids],kind='stable')]
    return ids,scores[ids]

def run(args):
    selection=json.loads(args.selection.read_text())
    raw=args.selection.read_bytes()
    gs,qs=independent_inputs(selection,'sunset2','morning')
    store,invalid=load_vectors(args.descriptors,gs+qs,hashlib.sha256(raw).hexdigest())
    if invalid:
        raise ValueError(f'Invalid inputs: {invalid}')
    bank=np.stack([store[w['id']] for w in gs])
    queries=np.stack([store[w['id']] for w in qs])
    ids=np.array([w['id'] for w in gs]); labels=[set(w['positive_ids']) for w in qs]
    rng=np.random.default_rng(20261128)
    torch.set_num_threads(2); torch.set_float32_matmul_precision('highest')
    if not torch.cuda.is_available(): raise RuntimeError('Jetson GPU required')
    flat=faiss.IndexFlatIP(bank.shape[1]); flat.add(bank)
    faiss.omp_set_num_threads(1)
    begin=clock()
    hnsw=faiss.IndexHNSWFlat(bank.shape[1],24,faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction=160; hnsw.add(bank)
    build_ms=(clock()-begin)/1e6
    cpu_calibration={}
    # Tune thread count from fixed gallery descriptors exclusively.
    test=bank[np.linspace(0,len(bank)-1,24,dtype=int)]
    for threads in (1,2,4,6):
        with threadpool_limits(limits=threads, user_api='blas'):
            for q in test[:8]: cpu_numpy(bank,q,50)
            durations=[]
            for _ in range(3):
                for q in test:
                    t=clock(); cpu_numpy(bank,q,50);durations.append((clock()-t)/1000)
            cpu_calibration[threads]=float(np.median(durations))
    nt=min(cpu_calibration,key=cpu_calibration.get)
    blas_limit=threadpool_limits(limits=nt,user_api='blas')
    gpu_bank=torch.from_numpy(bank).cuda()
    half_bank=gpu_bank.half()
    gpu_queries=list(torch.from_numpy(queries).cuda().unbind())
    torch.cuda.synchronize()
    exact=np.argsort(-(queries.astype('d') @ bank.astype('d').T),axis=1,kind='stable')
    def search(name,i,k):
        gpuq=gpu_queries[i]
        if name.startswith('gpu'):
            matrix=gpu_bank
            if name=='gpu_fp16':
                matrix=half_bank; gpuq=gpuq.half()
            scores,ix=torch.mv(matrix,gpuq).topk(k)
            return ix.cpu().numpy(), scores.cpu().numpy()
        q=queries[i] if name.endswith('_host') else gpuq.cpu().numpy()
        if name.startswith('blas'): return cpu_numpy(bank,q,k)
        index=hnsw if name.startswith('hnsw') else flat
        scores,ix=index.search(q[None,:],k)
        return ix[0],scores[0]
    names=['blas_gpu_input','faiss_flat_gpu_input','gpu_fp32','gpu_fp16',
           'hnsw_gpu_input','blas_host','faiss_flat_host','hnsw_host']
    output={}
    try:
        for k in (1,50):
            hnsw.hnsw.efSearch=128
            latency={name:[] for name in names}
            trials={name:[] for name in names}
            rankings={}
            for name in names:
                for i in range(12): search(name,i,k)
                out=np.stack([search(name,i,k)[0] for i in range(len(qs))])
                if np.any(out<0) or np.any(out>=len(bank)):raise ValueError(name)
                rankings[name]=out
            for rep in range(5):
                order=rng.permutation(len(qs))
                for name in rng.permutation(names):
                    ms=[]
                    for idx in order:
                        i=int(idx); t=clock()
                        picked,scored=search(name,i,k)
                        ms.append((clock()-t)/1000)
                    latency[name].extend(ms)
                    trials[name].append(float(np.mean(ms)))
            result={}
            for name in names:
                ranks=rankings[name]
                hits={depth:sum(any(x in labels[i] for x in ids[row[:depth]]) for i,row in enumerate(ranks))
                      for depth in (1,5,10,50) if depth<=k}
                overlap=np.mean([len(set(row)&set(ref[:k]))/k for row,ref in zip(ranks,exact)])
                result[name]=dict(**stats(latency[name]),trial_means_us=trials[name],hits=hits,
                    exact_top1_agreement=int(np.sum(ranks[:,0]==exact[:,0])),exact_topk_overlap=float(overlap),
                    query_rank_ids=[[str(x) for x in ids[row]] for row in ranks])
            output[k]=result
    finally: blas_limit.restore_original_limits()
    report=dict(gallery=len(bank),queries=len(queries),dim=bank.shape[1],samples_per_method=5*len(queries),
        backend_defs={'gpu_input':'descriptor already resident on GPU, host results including scores and IDs',
                      'host':'query resident in host memory, native CPU service, no GPU handoff'},
        calibration_gallery_cpu_top50_median_us=cpu_calibration,blas_threads=nt,hnsw=dict(M=24,efConstruction=160,
        efSearch=128,build_ms=build_ms,index_bytes=len(faiss.serialize_index(hnsw))),
        faiss=faiss.__version__,faiss_options=faiss.get_compile_options(),torch=torch.__version__,
        torch_matmul_precision=torch.get_float32_matmul_precision(),cuda=torch.version.cuda,
        power_mode=subprocess.getoutput('nvpmodel -q'),host=platform.node(),cpu_affinity=sorted(os.sched_getaffinity(0)),
        selection_sha256=hashlib.sha256(raw).hexdigest(),results=output)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    for k,rows in output.items():
        print(k,[(n,round(r['mean_us'],1),r['hits']) for n,r in rows.items()],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for p in ('selection','descriptors','out'):ap.add_argument('--'+p,type=Path,required=True)
    run(ap.parse_args())

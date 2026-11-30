"""B=1 whole-encoder wall timing with successive queries from the same variant."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import gc
import hashlib
import json
import random
from time import perf_counter_ns

import torch

from common import encode, load_model, rows_and_surfaces
from timing import distribution, save_json, snapshot
from variants import patched


def run():
    arms=['eager','triton_fp32','sdpa_matched','sdpa_auto']
    square=[[arms[(x+i)%4] for x in (0,1,3,2)] for i in range(4)]
    out=Path(__file__).resolve().parent/'results'/'sustained'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'summary.json').exists(): raise FileExistsError(out/'summary.json')
    rng=random.Random(20261129)
    gc.disable()
    with torch.inference_mode(), ExitStack() as stack:
        src,trunk,settings,head,gamma=load_model()
        samples=rows_and_surfaces(settings,src,number=8)
        models={'eager':trunk}
        for v in arms[1:]:
            cloned=deepcopy(trunk)
            stack.enter_context(patched(cloned,v))
            models[v]=cloned
        def call(v,x):
            return encode(src,models[v],head,gamma,x.to('cuda')).cpu()
        for v in arms:
            for _,x in samples:
                call(v,x)
        torch.cuda.synchronize()
        pre=snapshot()
        rows=[]
        for block in range(8):
            order=list(range(8))
            rng.shuffle(order)
            for pos,v in enumerate(square[block%4]):
                for i in range(5):
                    call(v,samples[order[(i+block)%8]][1])
                torch.cuda.synchronize()
                for slot,i in enumerate(order):
                    ident,x=samples[i]
                    torch.cuda.synchronize()
                    start=perf_counter_ns()
                    result=call(v,x)
                    torch.cuda.synchronize()
                    elapsed=(perf_counter_ns()-start)/1e6
                    rows.append({'block':block,'arm_position':pos,'slot':slot,'variant':v,'id':ident,'ms':elapsed})
                    del result
            print('block',block+1,'/ 8',flush=True)
        post=snapshot()
        def ms(rows,v):
            return [r['ms'] for r in rows if r['variant']==v]
        def mean(rows,v):
            vals=ms(rows,v)
            return sum(vals)/len(vals)
        summary={}
        for v in arms:
            def ratios(key,values):
                ans={}
                for value in values:
                    subset=[r for r in rows if r[key]==value]
                    ans[str(value)]=mean(subset,'eager')/mean(subset,v)
                return ans
            summary[v]={'wall_ms':distribution(ms(rows,v)), 'mean_speedup':mean(rows,'eager')/mean(rows,v),
                        'per_input_ratio':ratios('id',[ident for ident,_ in samples]),
                        'per_block_ratio':ratios('block',range(8)), 'per_slot_ratio':ratios('slot',range(8))}
        save_json(out/'measurements.json',rows)
        save_json(out/'summary.json',{'arms':arms,'square':square,'ids':[i for i,_ in samples],
             'scope':'Cached CPU MCTS -> FP32 normalized host descriptor, batch one each invocation. Pageable H2D, D2H and finishing sync included. No representation construction, retrieval or publication.',
             'schedule':'One full unmeasured pass per arm, followed by eight balanced randomized-input blocks/arm. Every contiguous same-arm block begins with five unmeasured encodes before eight measured encodes; all arms see identical shuffled input order in each superblock.',
             'n_per_arm':64,'unique_inputs':8,'batch_size':1,'clock_start':pre,'clock_end':post,
             'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),
             'arm_results':summary,
             'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('variants.py'),Path(__file__).with_name('common.py'),Path(__file__).with_name('fp32_attention.py')]}})
        print('SUSTAINED_COMPLETE',[(v,summary[v]['wall_ms']['mean']) for v in arms],flush=True)


if __name__=='__main__':
    run()

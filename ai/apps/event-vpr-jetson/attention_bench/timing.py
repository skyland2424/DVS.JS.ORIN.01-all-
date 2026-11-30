"""Compare eager and replacement attention using paired B=1 calls on real cached inputs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def snapshot():
    clocks = {}
    for pattern in ('/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq',
                    '/sys/class/devfreq/*/cur_freq', '/sys/class/thermal/thermal_zone*/temp'):
        import glob
        for name in glob.glob(pattern):
            try:
                p = Path(name)
                key = (p.parent / 'type').read_text().strip() if 'thermal_zone' in name else p.parent.resolve().as_posix()
                clocks[key] = int(p.read_text().strip())
            except (ValueError, OSError):
                continue
    return {'sysfs_readings': clocks, 'load_average': list(os.getloadavg())}


def collect_inputs(src, trunk, settings, head, gamma, n, common):
    samples = common.rows_and_surfaces(settings, src, number=n)
    per_case = {}
    current = {}
    handles = []
    names = {}
    for relative_name, module in common.attention_modules(trunk):
        name = 'backbone.' + relative_name
        if trunk.get_submodule(name) is not module:
            raise ValueError('Attention module identity changed: ' + name)
        parts = name.split('.')
        stage = int(parts[parts.index('stages')+1])+1
        mode = 'window' if 'att_window' in parts else 'grid' if 'att_grid' in parts else None
        if not mode or parts[-1] != 'self_attn':
            raise RuntimeError(f'Unrecognized model path: {name}')
        label = f's{stage}.{mode}'
        partition = name.rsplit('.', 1)[0]
        pair = partition.rsplit('.', 1)[0]
        cases = [(f'attention/{label}', name), (f'partition/{label}', partition)]
        if mode == 'window':
            cases.append((f'pair/s{stage}', pair))
        for case, path in cases:
            names[case] = path
            def capture_input(mod, args, key=case):
                current[key] = args[0].detach()
            handles.append(trunk.get_submodule(path).register_forward_pre_hook(capture_input))

        def capture_qkv(mod, args, output, attn=module, case='core/'+label):
            # Same storage and stride as pinned forward, including shared QKV projection storage.
            q, k, v = output.view(output.shape[0], -1, attn.num_heads, attn.dim_head*3).transpose(1,2).chunk(3,dim=3)
            current[case] = (q.detach(), k.detach(), v.detach(), attn.scale)
        handles.append(module.qkv.register_forward_hook(capture_qkv))
    expected = set(names) | {x.replace('attention/', 'core/') for x in names if x.startswith('attention/')}
    sample_ids = []
    try:
        for ident,x in samples:
            sample_ids.append(ident)
            current.clear()
            common.encode(src,trunk,head,gamma,x.to('cuda'))
            if set(current) != expected:
                raise RuntimeError('Missing/extra module boundary tensors')
            for key,value in current.items():
                per_case.setdefault(key, []).append(value)
            per_case.setdefault('encoder', []).append(x)
    finally:
        for h in handles:
            h.remove()
    torch.cuda.synchronize()
    return sample_ids, names, per_case


def distribution(x):
    a=np.asarray(x,dtype=np.float64)
    return dict(mean=float(a.mean()), sd=float(np.std(a,ddof=1)) if len(a)>1 else 0.,
                p10=float(np.percentile(a,10)),p50=float(np.percentile(a,50)),p90=float(np.percentile(a,90)),
                p95=float(np.percentile(a,95)),min=float(a.min()),max=float(a.max()))


def save_json(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def summary(rows, variants, ids):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['mode'],r['case']].append(r)
    out={}
    for (mode,case),items in grouped.items():
        group={}
        for v in variants:
            timings={r['pair']:r['ms'] for r in items if r['variant']==v}
            base={r['pair']:r['ms'] for r in items if r['variant']=='eager'}
            if set(timings) != set(base):
                raise RuntimeError('Incomplete paired benchmark')
            by_id=defaultdict(list)
            for r in items:
                if r['variant']==v:
                    by_id[r['id']].append((base[r['pair']],r['ms']))
            pairs=list(timings)
            paired_speed= sum(base.values())/sum(timings.values())
            per_input={ident:sum(x for x,_ in by_id[ident])/sum(y for _,y in by_id[ident]) for ident in ids}
            def ratio(subset):
                if not subset:
                    return None
                return sum(base[r['pair']] for r in subset) / sum(r['ms'] for r in subset)
            variant_rows = [r for r in items if r['variant']==v]
            by_position = {str(pos): ratio([r for r in variant_rows if r['position']==pos])
                           for pos in range(len(variants))}
            by_round = {str(rep): ratio([r for r in variant_rows if r['rep']==rep])
                        for rep in sorted({r['rep'] for r in variant_rows})}
            group[v]={'ratio_when_variant_measured_at_position':by_position, 'ratio_by_round':by_round,
                      'trials':len(timings),'distinct_inputs':len(by_id),'ms':distribution(list(timings.values())),
                      'eager_mean_over_variant_mean':paired_speed,
                      'paired_difference_ms_eager_minus_candidate':distribution([base[p]-timings[p] for p in pairs]),
                      'speedup_per_input_ratio_of_means':per_input}
        out.setdefault(mode,{})[case]=group
    return out


def run(args):
    import common
    import variants as impl
    if args.variants[0]!='eager' or len(set(args.variants))!=len(args.variants) or len(args.variants)<2:
        raise ValueError('First variant must be eager, with at least one distinct candidate')
    out=args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError(out/'summary.json')
    rng=random.Random(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    gc.disable()
    with torch.inference_mode(), ExitStack() as stack:
        src,trunk,settings,head,gamma=common.load_model()
        ids,names,inputs=collect_inputs(src,trunk,settings,head,gamma,args.inputs,common)
        models={'eager':trunk}
        for v in args.variants[1:]:
            variant_model=deepcopy(trunk)
            stack.enter_context(impl.patched(variant_model,v))
            models[v]=variant_model
        # Resolve module paths before starting the clocks.
        ops={}
        for case in inputs:
            for v in args.variants:
                if case=='encoder':
                    def op(x, model=models[v]):
                        return common.encode(src,model,head,gamma,x.to('cuda')).cpu()
                elif case.startswith('core/'):
                    def op(qkv, variant=v):
                        q,k,vv,scale=qkv
                        return impl.core(q,k,vv,scale,variant=variant)
                else:
                    op=models[v].get_submodule(names[case])
                ops[case,v]=op
        cases=list(inputs)
        checks={}
        output_layout={}
        for case in cases:
            checks[case]={v:0. for v in args.variants}
            for idx in range(len(ids)):
                x=inputs[case][idx]
                y=ops[case,'eager'](x)
                if idx==0:
                    output_layout[case]={'eager':{'shape':list(y.shape),'stride':list(y.stride()),'storage_offset':y.storage_offset()}}
                for v in args.variants[1:]:
                    cand=ops[case,v](x)
                    if cand.shape!=y.shape or cand.dtype!=torch.float32 or not torch.isfinite(cand).all():
                        raise ValueError(f'Bad output: {case}/{v}/{ids[idx]}')
                    if idx==0:
                        output_layout[case][v]={'shape':list(cand.shape),'stride':list(cand.stride()),'storage_offset':cand.storage_offset()}
                    if v!='sdpa_auto' and (y.stride()!=cand.stride() or y.storage_offset()!=cand.storage_offset()):
                        raise ValueError(f'Physical output layout differs for matched variant at {case}')
                    err=float((y-cand).abs().max())
                    checks[case][v]=max(checks[case][v],err)
        # Record layouts including storage offsets; no forced contiguity conversions on Q/K/V.
        layouts={}
        for case,examples in inputs.items():
            x=examples[0]
            tensors=x[:3] if isinstance(x,tuple) else (x,)
            layouts[case]=[{'shape':list(t.shape),'stride':list(t.stride()),'storage_offset':t.storage_offset(),
                            'dtype':str(t.dtype),'device':str(t.device)} for t in tensors]
        for i in range(args.warmup):
            for case in cases:
                for v in args.variants:
                    ops[case,v](inputs[case][i%len(ids)])
        torch.cuda.synchronize()
        pre=snapshot()
        rows=[]
        # Set up CUDA events once, outside primary wall measurements.
        estart,eend=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        estart.record();eend.record();eend.synchronize()
        if len(args.variants)==4:
            # Even-arm Williams square: each arm occupies each position once and
            # each ordered pair occurs once as immediate neighbors across 4 rows.
            orders=[tuple(args.variants[(offset+x)%4] for x in (0,1,3,2)) for offset in range(4)]
        else:
            orders=list(itertools.permutations(args.variants))
        if args.repeats % len(orders):
            raise ValueError('Primary wall repetitions must span complete order cycles')
        for mode,nround in [('wall',args.repeats),('cuda_span',args.event_repeats)]:
            for rep in range(nround):
                # Each input/case is a matched block, variants alternate/cycle order across rounds.
                blocks=[(i,case) for i in range(len(ids)) for case in cases]
                rng.shuffle(blocks)
                for idx,case in blocks:
                    # With three arms and six rounds, all six permutations appear once
                    # per input/site, balancing position and immediate predecessor.
                    order=orders[(rep+idx+cases.index(case))%len(orders)]
                    for pos,v in enumerate(order):
                        x=inputs[case][idx];op=ops[case,v]
                        torch.cuda.synchronize()
                        if mode=='wall':
                            before=perf_counter_ns()
                            y=op(x)
                            torch.cuda.synchronize()
                            ms=(perf_counter_ns()-before)/1e6
                        else:
                            estart.record()
                            y=op(x)
                            eend.record();eend.synchronize()
                            ms=estart.elapsed_time(eend)
                        rows.append(dict(mode=mode,case=case,variant=v,id=ids[idx],rep=rep,
                                         pair=f'{rep}-{idx}',position=pos,ms=ms))
                        del y
                print(mode,rep+1,'/',nround,flush=True)
        post=snapshot()
        save_json(out/'measurements.json',rows)
        save_json(out/'summary.json',{'protocol':{'attention_variants':args.variants,'input_ids':ids,
                   'batch_size':1,'warmup_rounds':args.warmup,'wall_repetitions_per_id':args.repeats,
                   'event_repetitions_per_id':args.event_repeats,'seed':args.seed,'torch':torch.__version__,
                   'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'float32_precision':torch.get_float32_matmul_precision(),
                   'arithmetic_scope':'Inputs, parameters and outputs are FP32. Runtime TF32 settings alone do not establish the precision of every instruction inside a fused kernel; consult the separate backend audit.',
                   'cuda_matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_tf32':torch.backends.cudnn.allow_tf32,'process_cpu_threads':torch.get_num_threads(),
                   'ordering':'Shuffled (case,input) per round; four-arm balanced Williams rows, or all permutations with fewer arms. Primary repeats cover full cycles. CUDA-span uses a separate, shorter schedule.',
                   'order_cycle':orders,
                   'measurement':'Unprofiled host wall with synchronization before (excluded) and after (included). Separate CUDA event run measures stream span including possible CPU submission gaps. No profiler/hooks inside timed calls. Local scopes GPU input/output; encoder cached pageable CPU MCTS to host final descriptor. No acquisition, representation or search.',
                   'sampling':'Repeated calls to eight or fewer selected real queries, not independent route draws. Variability and per-input ratios are descriptive.',
                   'clocks_before':pre,'clocks_after':post,'peak_allocated_bytes_including_preloaded_activations_and_cloned_models':torch.cuda.max_memory_allocated()},
                   'input_layouts':layouts,'output_layouts':output_layout,'capture_output_max_abs_delta':checks,'timings':summary(rows,args.variants,ids),
                   'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'variants.py',HERE/'common.py']}})
    print('TIMING_COMPLETE',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variants',nargs='+',required=True)
    p.add_argument('--inputs',type=int,default=8)
    p.add_argument('--warmup',type=int,default=4)
    p.add_argument('--repeats',type=int,default=6)
    p.add_argument('--event-repeats',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261128)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not (2<=a.inputs<=8 and 1<=a.warmup<=16 and 2<=a.repeats<=20 and 1<=a.event_repeats<=8):
        p.error('Invalid bounded experiment parameters')
    run(a)

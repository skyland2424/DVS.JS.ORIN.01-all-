"""Separately measure PyTorch CUDA allocator high-water marks for native-stride attention."""
import argparse
import json
import torch
from common import RESULTS, attention_modules, encode, load_model, rows_and_surfaces
from variants import core, qkv_from


@torch.inference_mode()
def main(methods):
    src,trunk,settings,head,gamma=load_model()
    [(wid,cpu)]=rows_and_surfaces(settings,src,number=1)
    inputs={}
    def remember(name):
        def capture(module,args):
            inputs[name]=(qkv_from(module,args[0]),module.scale)
        return capture
    hooks=[m.register_forward_pre_hook(remember(name)) for name,m in attention_modules(trunk)]
    try:
        encode(src,trunk,head,gamma,cpu.cuda())
    finally:
        for h in hooks: h.remove()
    torch.cuda.synchronize()
    rows=[]
    for name,(qkv,scale) in inputs.items():
        q,k,v=qkv
        for method in methods:
            for _ in range(2):core(q,k,v,scale,method)
            torch.cuda.synchronize()
            base=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            y=core(q,k,v,scale,method)
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()
            after=torch.cuda.memory_allocated()
            rows.append(dict(module=name,method=method,shape=list(q.shape),strides=list(q.stride()),
                             incremental_peak_bytes=peak-base,active_delta_with_returned_output_bytes=after-base,
                             output_stride=list(y.stride()), logical_output_bytes=y.numel()*y.element_size()))
            del y
    out=dict(input_id=wid,scope='Core only, real GPU-resident Q/K/V, warmed. PyTorch allocated tensor bytes; includes returned output. Not total device memory use, bytes transferred or bandwidth.',rows=rows)
    (RESULTS/'allocator.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(r['shape'],r['method'],r['incremental_peak_bytes']) for r in rows if 'att_window' in r['module']])
if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods', nargs='+', choices=('eager', 'triton_fp32', 'sdpa_math', 'sdpa_matched', 'sdpa_auto'))
    main(parser.parse_args().methods)

"""Check predicted IDs against alternative GPS times without altering any baseline labels."""
import json
import math
from itertools import product
from pathlib import Path
from select_route_eval import read_rmc, distance

ROOT=Path(__file__).resolve().parents[1]
def read(path): return json.loads(path.read_text())
def position(w, shifts, tracks):
    fixes=tracks[w['traversal']]
    result=[]
    for shift in shifts:
        t=w['elapsed_s']+shift
        lo,hi=math.floor(t), math.ceil(t)
        if lo not in fixes or hi not in fixes:
            return None
        f=t-lo
        result.append({k: fixes[lo][k]*(1-f)+fixes[hi][k]*f for k in ('lat','lon')})
    return result

def sensitivity(pred,windows,tracks,qshifts,rshifts):
    offsets=list(product(qshifts,rshifts))
    counts=[0]*len(offsets)
    changed=[];missing=[];details=[]
    for qid,rid in pred.items():
        q=position(windows[qid],qshifts,tracks)
        r=position(windows[rid],rshifts,tracks)
        if q is None or r is None:
            missing.append(qid)
            continue
        ds=[distance(a,b) for a,b in product(q,r)]
        nominal=distance(windows[qid],windows[rid])
        flags=[v<=70.0 for v in ds]
        counts=[n+f for n,f in zip(counts,flags)]
        if len(set([nominal<=70,*flags]))>1: changed.append(qid)
        details.append(dict(id=qid,nominal_distance_m=nominal,shifted_distances_m=ds))
    return dict(comparable=len(details),missing_fixes=missing,queries_changing_under_any_tested_shift=changed,
        offset_pairs_query_reference_seconds=offsets,hit_counts=counts,
        nominal_hits_on_comparable_set=sum(v['nominal_distance_m']<=70 for v in details),per_query=details)

def main():
    tracks={t:read_rmc(t)[0] for t in ('morning','sunset2')}
    out={}
    for label, dataset, verifier in [('global_311','route_eval',False),('verified_311','route_eval',True),
                                     ('global_621','route_dense',False)]:
        selection=read(ROOT/'data'/dataset/'selection.json')
        windows={w['id']:w for w in selection['windows']}
        if verifier:
            qs=read(ROOT/'results/geometric_verification/verification.json')['per_query']
            pred={q['id']:q['geometric_top1_id'] for q in qs}
        else:
            qs=read(ROOT/'results'/dataset/'evaluation.json')['per_query']
            pred={q['id']:q['ranked'][0]['id'] for q in qs}
        out[label] = {
            'subsecond':sensitivity(pred,windows,tracks,[-0.5,0,0.5],[-0.5,0,0.5]),
            'overlay_clock_scenario':sensitivity(pred,windows,tracks,[-5,-4],[-4,-3])
        }
    for k,d in out.items():
        for label,v in d.items():
            print(k,label,v['comparable'],v['nominal_hits_on_comparable_set'],v['hit_counts'],len(v['queries_changing_under_any_tested_shift']))
    (ROOT/'results/controlled_validation/clock_sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

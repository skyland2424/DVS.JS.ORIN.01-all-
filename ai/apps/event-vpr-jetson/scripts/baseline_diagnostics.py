"""Summarize frozen global rankings without touching their source files."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/controlled_validation'
OUT.mkdir(parents=True,exist_ok=True)
base=ROOT/'results/route_eval'
selection=ROOT/'data/route_eval/selection.json'
protected=[selection, ROOT/'data/route_eval/selection.sha256',
           ROOT/'data/route_eval/windows/range-manifest.json',*sorted(base.glob('*')),
           ROOT/'data/parity/input-manifest.json',ROOT/'data/geo_smoke/selection.json',
           ROOT/'scripts/check_global_scores.py',ROOT/'scripts/test_evaluate_route.py',
           *sorted((ROOT/'results/eventgem_parity').glob('*.*')),
           ROOT/'results/geo_smoke/result.json']
locks={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
lockfile=OUT/'baseline_integrity.json'
if lockfile.exists():
    if json.loads(lockfile.read_text()) != locks:
        raise SystemExit('Frozen baseline changed')
else:
    lockfile.write_text(json.dumps(locks,indent=2)+'\n')
def summarize(result_dir, selection_path, filename):
    report=json.loads((result_dir/'evaluation.json').read_text())
    N=report['gallery']['selected'] if 'selected' in report['gallery'] else sum(w['role']=='reference' for w in json.loads(selection_path.read_text())['windows'])
    ks=(1,5,10,50)
    rows=[]
    wrong=Counter()
    highest_wrong=Counter()
    for q in report['per_query']:
        ranks=q['ranked']
        pos=[r for r in ranks if r['within_radius']]
        neg=[r for r in ranks if not r['within_radius']]
        p=len(pos)
        assert p==len(q['positive_ids']) and len(ranks)==N
        random={k: 1 - math.comb(N-p,k)/math.comb(N,k) for k in ks}
        rows.append(dict(id=q['id'],positive_count=p,nearest_positive_m=min(r['gps_distance_m'] for r in pos),
            best_positive=pos[0],best_negative=neg[0],margin=pos[0]['score']-neg[0]['score'],random_recall=random,
            top1_is_correct=ranks[0]['within_radius']))
        highest_wrong[neg[0]['id']]+=1
        if not ranks[0]['within_radius']:
            wrong[ranks[0]['id']]+=1

    def quantiles(values):
        return dict(zip(('min','p25','median','p75','max'),map(float,np.percentile(values,[0,25,50,75,100]))))
    res=dict(gallery_size=N,queries=len(rows),positives=quantiles([q['positive_count'] for q in rows]),
        mean_positives=float(np.mean([q['positive_count'] for q in rows])),
        random_recall={k:float(np.mean([q['random_recall'][k] for q in rows])) for k in ks},
        nearest_positive_m=quantiles([q['nearest_positive_m'] for q in rows]),
        margin_all=quantiles([r['margin'] for r in rows]),
        margin_hits=quantiles([r['margin'] for r in rows if r['top1_is_correct']]),
        margin_misses=quantiles([r['margin'] for r in rows if not r['top1_is_correct']]),
        incorrect_top1_frequency=wrong.most_common(),highest_negative_frequency=highest_wrong.most_common(),
        per_query=rows)
    (OUT/filename).write_text(json.dumps(res,indent=2)+'\n')
    return res

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-dense',action='store_true')
    args=parser.parse_args()
    runs=[(base, selection, 'diagnostics.json')]
    if args.include_dense:
        runs.append((ROOT/'results/route_dense',ROOT/'data/route_dense/selection.json','dense_diagnostics.json'))
    for paths in runs:
        result=summarize(*paths)
        print(result['gallery_size'], result['random_recall'], result['margin_all'], result['nearest_positive_m'])

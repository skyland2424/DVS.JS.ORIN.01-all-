"""Build the preregistered 1-second gallery, sharing the original query/reference vectors."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from select_route_eval import HALF_WINDOW_US, ORIGIN, read_rmc
from select_geo_fixture import distance

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'data/route_eval'
BASE = ROOT / 'results/route_eval'
DATA = ROOT / 'data/route_dense'
RES = ROOT / 'results/route_dense'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj, frozen=False):
    text = json.dumps(obj, indent=2, allow_nan=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    if frozen and path.exists() and path.read_text()!=text:
        raise ValueError(f'Frozen selection differs: {path}')
    path.write_text(text)


def freeze():
    old = read(OLD/'selection.json')
    original = [w for w in old['windows'] if w['role']=='reference']
    queries = [w.copy() for w in old['windows'] if w['role']=='query']
    fixes, _ = read_rmc('sunset2')
    summary = old['traversals']['sunset2']
    schedule = range(2,summary['gps_span_s'],2)
    additions, missing = [], []
    for sec in schedule:
        ident = f'd{sec:04d}'
        mid = ORIGIN['sunset2'] + sec*1_000_000
        if sec not in fixes:
            missing.append(dict(id=ident,elapsed_s=sec,mid_us=mid,
                                reason='missing valid GPS fix at scheduled second'))
        else:
            additions.append(dict(id=ident,role='reference',traversal='sunset2',elapsed_s=sec,
                                  **fixes[sec],start_us=mid-HALF_WINDOW_US,end_us=mid+HALF_WINDOW_US))
    refs = sorted(original+additions,key=lambda r:r['elapsed_s'])
    for q in queries:
        ranked=sorted((distance(q,r),r['id']) for r in refs)
        incorrect=[(d,i) for d,i in ranked if d>70]
        q.update(positive_ids=[i for d,i in ranked if d<=70],nearest_reference_id=ranked[0][1],
                 nearest_reference_distance_m=ranked[0][0],nearest_incorrect_id=incorrect[0][1],
                 nearest_incorrect_distance_m=incorrect[0][0],
                 distractors_70_to_140m=sum(d<=140 for d,i in incorrect))
    add_selection = {'experiment':'route_dense_new_even_second_clips','windows':additions}
    save(DATA/'additions.json',add_selection,True)
    dense = dict(old,experiment='route_dense_morning_v1',
                 selection='Retain the frozen Morning queries and odd-second Sunset2 references. Add all GPS-valid even elapsed seconds between the first and last scheduled odd-second references; omit missing GPS with no replacement. Recompute all labels from the combined gallery before scoring.',
                 original_selection_sha256=digest(OLD/'selection.json'), additions_sha256=digest(DATA/'additions.json'),
                 windows=refs+queries,no_positive_query_ids=[q['id'] for q in queries if not q['positive_ids']])
    dense['traversals']=dict(old['traversals'],sunset2=dict(summary,
             count_scheduled=summary['count_scheduled']+len(schedule),count_selected=len(refs),
             missing_scheduled=sorted(summary['missing_scheduled']+missing,key=lambda x:x['elapsed_s'])))
    save(DATA/'selection.json',dense,True)
    (DATA/'selection.sha256').write_text(digest(DATA/'selection.json')+'  selection.json\n')
    print('new, combined references, retained queries:',len(additions),len(refs),len(queries))


def combine():
    frozen=read(DATA/'selection.json')
    rows={}
    source_hashes={}
    compatible=None
    for selection, npz in ((OLD/'selection.json',BASE/'post_head.npz'),
                           (DATA/'additions.json',RES/'addition_vectors.npz')):
        meta=read(npz.with_suffix('.json'))
        source_hashes[str(npz.relative_to(ROOT))]=digest(npz)
        if meta['archive_sha256']!=digest(npz) or meta['selection_sha256']!=digest(selection) or meta['invalid']:
            raise ValueError('Missing descriptors or mismatched source archive')
        keys=('descriptor_stage','metric','trunk_sha256','head_sha256','integration_ms','clip_filter',
              'batch_size','device','torch','eventgem_commit','superevent_commit')
        conf={k:meta[k] for k in keys}
        if compatible is not None and conf!=compatible: raise ValueError('Encoder settings changed')
        compatible=conf
        with np.load(npz,allow_pickle=False) as d:
            if d['selection_sha256'].item()!=digest(selection): raise ValueError('Archive selection changed')
            ids=d['ids'].tolist()
            if len(set(ids))!=len(ids) or set(ids)&set(rows): raise ValueError('Duplicate descriptor IDs')
            if ids!=[r['id'] for r in read(selection)['windows']]: raise ValueError('Source ID order changed')
            rows.update(zip(ids,d['vectors'],strict=True))
    ids=[w['id'] for w in frozen['windows']]
    if set(ids)!=set(rows) or len(ids)!=len(rows): raise ValueError('Coverage differs from freeze')
    v=np.stack([rows[i] for i in ids])
    if v.dtype!=np.float32 or v.shape!=(len(ids),2048): raise ValueError('Invalid archive layout')
    with NamedTemporaryFile(dir=RES,suffix='.npz',delete=False) as temp:
        np.savez(temp,ids=np.asarray(ids),vectors=v,selection_sha256=digest(DATA/'selection.json'),
                 descriptor_stage=compatible['descriptor_stage'],metric=compatible['metric'])
    path=RES/'post_head.npz'
    Path(temp.name).replace(path)
    with np.load(path,allow_pickle=False) as d:
        if not np.array_equal(d['vectors'],v): raise ValueError('Combined vectors changed when persisted')
    save(RES/'post_head.json',dict(**compatible,source_archives=source_hashes,
         selection_sha256=digest(DATA/'selection.json'),archive_sha256=digest(path),
         windows=len(ids),invalid={},baseline_vectors_used_without_reencoding=409))


def compare():
    a,b=read(BASE/'evaluation.json'),read(RES/'evaluation.json')
    def per_query(doc): return {r['id']:r for r in doc['per_query']}
    p,q=per_query(a),per_query(b)
    if set(p)!=set(q): raise ValueError('Paired query IDs differ')
    report={'baseline':str(BASE/'evaluation.json'),'dense':str(RES/'evaluation.json'),
            'query_count':len(q),'selection_sha256':digest(DATA/'selection.json'),'paired':{}}
    for k in ('1','5','10','50'):
        def hit(row): return bool(row['positive_ranks'] and row['positive_ranks'][0] <= int(k))
        c=Counter((hit(p[i]),hit(q[i])) for i in p)
        report['paired'][k]=dict(baseline_hits=sum(n for (a,b),n in c.items() if a),
            dense_hits=sum(n for (a,b),n in c.items() if b),gained=c[False,True],lost=c[True,False],
            both_hits=c[True,True],both_misses=c[False,False])
    report['baseline_top1_error_m']=a['top1_error_m_gps_evaluable_with_prediction']
    report['dense_top1_error_m']=b['top1_error_m_gps_evaluable_with_prediction']
    for label, records in (('baseline',p),('dense',q)):
        counts=[len(row['positive_ids']) for row in records.values()]
        report[label+'_positive_counts']={'min':min(counts),'median':float(np.median(counts)),'max':max(counts)}
    report['dense_top1_from_additions']=sum(row['ranked'][0]['id'].startswith('d') for row in q.values())
    report['top1_gained_query_ids']=[i for i in p if not p[i]['hit']['1'] and q[i]['hit']['1']]
    report['top1_lost_query_ids']=[i for i in p if p[i]['hit']['1'] and not q[i]['hit']['1']]
    save(RES/'paired.json',report)
    print(json.dumps(report['paired'],indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=('freeze','combine','compare'))
    {'freeze':freeze,'combine':combine,'compare':compare}[ap.parse_args().action]()

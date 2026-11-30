"""Independent complete-array comparisons against installed EventCV on real RAW2 replay and boundary fixtures."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import struct
import sys

import eventcv
import numpy as np

HERE = Path(__file__).resolve().parent
NRV = HERE.parents[1]
ROOT = NRV.parent
sys.path.insert(0,str(NRV/'adapter'))
from contract import Frame, Window, WindowBuilder, records, represent


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def array_hash(a): return hashlib.sha256(a.tobytes()).hexdigest()


def check(ok,msg):
    if not ok:raise ValueError(msg)


def independent_event_rows(window):
    """Scalar, written from the SDK's 6-byte group contract. Avoid sharing vectorized bit-unpack or hot-pixel code."""
    n=sum(sum(mask.bit_count() for mask in fr.data[4::6]) for fr in window.frames)
    a=np.empty((n,4),np.int64)
    cursor=0
    for fr in window.frames:
        t=(fr.ready-window.start)//1000
        for x,y,mask,p in struct.iter_unpack('<HHBB',fr.data):
            if x>959 or y>719 or y%8!=0 or p not in (0,1):
                raise ValueError('Invalid group')
            while mask:
                low_bit=mask & -mask
                bit=low_bit.bit_length()-1
                a[cursor]=((x//3),((y+bit)//3),t,int(p==0))
                mask-=low_bit
                cursor+=1
    check(cursor==n,'scalar event count changed')
    return a


def same(a,b):
    return a is b if a is None or b is None else a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def oracle(window):
    rows=independent_event_rows(window)
    x={'events':len(rows),'row_hash':array_hash(rows),'after':0,'hot_pixels':0,
       'anchor_us':None,'tensor_sha256':None,'raw_max_us':None,'on_events':0,'off_events':0}
    state=np.zeros((4,240*320),dtype=np.int32);state[1:3].fill(-1)
    x['_state']=state.reshape(4,240,320)
    if not len(rows):return None,x
    reader=eventcv.from_numpy(rows,order='xytp',sensor_size=(320,240),time_unit='us')
    keep=reader.hot_pixel_filter(n_std=3.)
    filtered=keep.numpy()
    # Compare API filter to an additional scalar population-variance calculation over
    # active 320x240 pixels in row-major order with multiplicity across both polarities.
    bins=np.bincount(rows[:,1]*320+rows[:,0],minlength=240*320)
    state[0]=bins
    for pol in (0,1):
        matching=rows[rows[:,3]==pol]
        np.maximum.at(state[1+pol],matching[:,1]*320+matching[:,0],matching[:,2])
    counts=bins[bins!=0].tolist()
    mean=sum(counts)/len(counts)
    # Rust Iterator::sum uses serial f64 addition; Python 3.12 sum(float) is compensated.
    ss=0.0
    for n in counts:ss+=(float(n)-mean)*(float(n)-mean)
    cutoff=mean+3*math.sqrt(ss/len(counts))
    state[3]=bins>cutoff
    retained=rows[bins[rows[:,1]*320+rows[:,0]]<=cutoff]
    check(np.array_equal(filtered,retained),'independent hot mask or event chronology differs from installed EventCV')
    surface=keep.mcts(max_window_ms=50.).numpy()
    check(surface.dtype==np.float32 and surface.shape==(10,240,320),'EventCV changed shape')
    x.update(after=len(retained),hot_pixels=int(np.sum(bins>cutoff)),threshold=cutoff,
             anchor_us=int(retained[:,2].max()) if len(retained) else None,
             raw_max_us=int(rows[:,2].max()),on_events=int(np.sum(rows[:,3])),off_events=int(np.sum(rows[:,3]==0)),
             tensor_sha256=array_hash(surface),active_pixels=len(counts))
    return (surface if np.any(surface) else None),x


def window(*frames):
    origin=200_000_000
    w=Window(0,origin)
    for i,(delta_ns,items) in enumerate(frames):
        buf=b''.join(struct.pack('<HHBB',*record) for record in items)
        f=Frame(i,origin+delta_ns,i,i,1,0,0,buf,len(items));w.add(f)
    return w


def fixed_fixtures():
    cold=[(3*i,0,1,0) for i in range(1,11)]
    # Mean + 3 population standard deviations equals 11 exactly with 9 counts
    # of one and a count of eleven (mean=2, standard deviation=3).
    equality=window((30_000,cold[:9]),(40_000,[(0,0,1,1)]*11))
    # With an eleventh active pixel, the same newest hot pixel exceeds threshold.
    # Its events set no recency anchor even when its polarity is the opposite.
    almost_equal=window((30_000,cold[:9]),(40_000,[(0,0,1,1)]*12))
    newest_hot=window((100_000,cold),(900_000,[(0,0,1,i%2) for i in range(11)]))
    # Every set bit plus every repeated occurrence counts even when a 3:1
    # projection and same-microsecond floor collapse all polarities/coordinates.
    collisions=window((5,[(0,0,7,0),(1,0,7,1),(2,0,7,1)]),
                      (999,[(0,0,3,1),(959,712,128,1)]),
                      (1_000,[(1,0,4,0),(958,712,128,0)]))
    # Exact integer and submicrosecond edges of the monotonic-to-us floor and
    # a low-occupancy window with one event and tied mixed polarities.
    edges=window(*[(ns,[(x,8,128,ns%2)]) for x,ns in enumerate([0,999,1000,1001,49_999_999])])
    mixed=window((15_000,[(3,0,1,0),(3,0,1,1)]),(49_500_000,[(9,0,1,0)]))
    same_pol=window((0,[(0,0,1,0)]),(44_000_000,[(1,0,1,0)]),(49_000_000,[(2,0,1,1)]))
    empty=window((0,[]))
    zero=window((0,[(0,0,0,0)]))
    # Stress maximum 32-bit count intermediates in variance, under the 250k-group window cap.
    dense=window((0,cold),(50_000,[(0,0,1,0)]*66000))
    return {'hot_exact_threshold':equality,'hot_sub_ulp_below_integer':almost_equal,'hot_post_filter_anchor':newest_hot,
            'native_collisions':collisions,'time_floor_and_edges':edges,'same_timestamp_mixed_polarities':mixed,
            'latest_per_polarity':same_pol,'empty':empty,'zero_mask':zero,'hot_squared_count_gt_uint32':dense}


def compare(window, direct):
    expected,details=oracle(window)
    state=details.pop('_state')
    details['state_hashes_counts_off_on_mask']=[array_hash(s) for s in state]
    actual,base=represent(window)
    check(same(actual,expected) and base['expanded_events']==details['events']
          and base.get('after_hot_pixel_events',0)==details['after'] and base['events_sha256']==details['row_hash'],
          'Independent oracle differs from installed reference adapter')
    if direct:
        from direct_groups import inspect_groups
        tested,meta=direct(window)
        diagnostic,_,debug=inspect_groups(window)
        check(same(tested,diagnostic),'Debug path changed tensor')
        check(np.array_equal(state,debug),'Direct 4-plane intermediate state differs from independently enumerated pixel counts/latest OFF/latest ON/hot mask')
        check(meta.get('postfilter_reference_time_us')==details['anchor_us'],'Direct anchor differs from EventCV reference')
        check(meta['events_sha256']==details['row_hash'],'Direct canonical event-order hash differs')
        check(meta['filtered_pixels']==details['hot_pixels'],'Direct hot-pixel count differs')
        if 'threshold'in details:check(meta['hot_threshold']==details['threshold'],'Direct cutoff differs from installed source formula')
        if not same(tested,expected):
            if tested is None or expected is None:raise ValueError('Different empty disposition')
            diff=np.abs(expected.astype(float)-tested.astype(float));imax=np.unravel_index(diff.argmax(),diff.shape)
            raise ValueError(f'Candidate tensor differs: {np.sum(tested!=expected)} values, max {diff[imax]} at {imax}; {tested[imax]} vs {expected[imax]}')
        check(meta['expanded_events']==details['events'],'Direct event count changed')
        check(meta.get('after_hot_pixel_events',0)==details['after'],'Direct post-filter count changed')
        for name in ('hot_pixel_count','hot_pixels_removed'):
            if name in meta:check(details['hot_pixels']==meta[name],name)
        if meta.get('tensor_sha256') is not None:check(meta['tensor_sha256']==details['tensor_sha256'],'Direct tensor metadata hash mismatch')
    details['status']='descriptor' if expected is not None else 'no_evidence'
    return details


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference-only',action='store_true')
    args=ap.parse_args();spec=json.loads((HERE/'contract.json').read_text())
    direct=None
    if not args.reference_only:
        from direct_groups import initialize,represent_groups
        initialize();direct=represent_groups
    out={'contract_sha256':sha(HERE/'contract.json'),'reference_only':args.reference_only,
         'eventcv':importlib.metadata.version('eventcv'),'fixtures':{},'captures':{}}
    for name,w in fixed_fixtures().items():
        info=compare(w,direct)
        if name=='hot_exact_threshold':check(info['threshold']==11 and info['hot_pixels']==0,'strict hot threshold boundary')
        if name=='hot_sub_ulp_below_integer':check(info['threshold']<12 and info['hot_pixels']==1,'floating threshold roundoff regression')
        if name=='hot_post_filter_anchor':check(info['hot_pixels']==1 and info['anchor_us']==100 and info['raw_max_us']==900,'wrong filtered anchor')
        if name=='native_collisions':check(info['events']==14 and info['on_events']==5,'lost repeated reduced event')
        out['fixtures'][name]=info
    for bad in [(960,0,1,0),(1,720,1,0),(1,719,1,1),(1,8,1,2)]:
        w=window((0,[bad]))
        for label,fn in [('oracle',oracle),('reference',represent),('groups',direct)]:
            if fn is None:continue
            try: fn(w)
            except (ValueError,RuntimeError):continue
            raise ValueError(f'{label} accepted malformed input {bad}')
    out['malformed_cases_rejected']=4
    for name,input in spec['captures'].items():
        p=ROOT/input['source']; golden_path=ROOT/input['golden_log'];b=WindowBuilder()
        check(sha(p)==input['source_sha256'] and sha(golden_path)==input['golden_log_sha256'],'Changed archived fixture')
        rows={j['id']:j for line in golden_path.read_text().splitlines() if (j:=json.loads(line))}
        result=[]
        for fr in records(p):
            for w in b.feed(fr):
                ident=f'w{w.index:06d}';old=rows[ident]
                check(w.digest.hexdigest()==old['membership_sha256'] and sorted(w.reasons)==old['reasons'],'Membership/discontinuity changed')
                info={'status':'excluded'} if w.reasons else compare(w,direct)
                check(old['status']==info['status'] and old.get('tensor_sha256')==info.get('tensor_sha256'),'Frozen tensor or eligibility changed')
                if info['status']=='descriptor':
                    check(old['events_sha256']==info['row_hash'],'Frozen expanded-event order or equality changed')
                result.append(dict(id=ident,reasons=sorted(w.reasons),**info))
        if b.cur is not None and b.prev.ready>=b.cur.start:
            ident=f'w{b.cur.index:06d}'
            check(rows[ident]['status']=='incomplete_last_window','Unexpected incomplete tail')
            result.append(dict(id=ident,status='incomplete_last_window'))
        check(set(rows)=={w['id'] for w in result},'Changed denominator')
        out['captures'][name]={'windows':result}
        print(name,len(result),sum(r['status']=='descriptor' for r in result),flush=True)
    out['status']='REFERENCE_OK' if args.reference_only else 'PASS'
    name='reference_oracle.json' if args.reference_only else 'oracle.json'
    (HERE/name).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()

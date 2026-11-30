"""Cover all physically representable integer-us recencies under a 50 ms host window."""
import hashlib
import json
import numpy as np
from oracle import HERE, check, window, compare
from direct_groups import initialize, represent_groups


def pixel_events(idx):
    # Unique reduced pixel. Each polarity fires once, giving uniform count 2.
    x=3*(idx%320); y=3*(idx//320)
    return [(x,y//8*8,1<<(y%8),p) for p in (0,1)]


def main():
    initialize();coverage=np.zeros(50_000,dtype=np.uint8);chunks=[]
    for lo in range(0,50_000,4000):
        hi=min(lo+4000,50_000)
        frames=[((49_999-age)*1000,pixel_events(age-lo)) for age in range(hi-1,lo-1,-1)]
        # Give every independent chunk the same last-retained event clock.
        frames.append((49_999_000,pixel_events(hi-lo)))
        w=window(*frames)
        j=compare(w,represent_groups)
        check(j['anchor_us']==49999 and j['hot_pixels']==0,'Unexpected age anchor or mask')
        check(j['events']==2*(hi-lo+1) and j['after']==j['events'],'Expected both polarities once per selected pixel and one reference anchor')
        coverage[lo:hi]+=1
        chunks.append(dict(ages_first=lo,ages_last=hi-1,frames=len(frames),
                           native_groups=w.count,distinct_non_anchor_pixels=hi-lo,
                           tensor_sha256=j['tensor_sha256'],state_hashes_counts_off_on_mask=j['state_hashes_counts_off_on_mask']))
    check(np.all(coverage==1),'Age coverage incomplete or repeated')
    report=dict(status='PASS',age_unit='microseconds',ages_inclusive=[0,49999],ages_tested=int(coverage.sum()),
                per_age_polarities=2,window_scales=5,distinct_age_polarity_horizon_cases=500000,
                windows=len(chunks),max_frames_per_window=max(c['frames'] for c in chunks),
                fixed_active_pixel_event_count=2,mean_plus_three_sigma=2.,
                checks='All ten complete FP32 tensor planes byte-for-byte equal among the original adapter, scalar expansion through installed EventCV, native direct production, and native debug output. Counts, latest polarity times, mask, ordered event hash and final anchor checked for each chunk.',
                chunks=chunks)
    (HERE/'all_age_stress.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['status'],report['ages_tested'],report['windows'])

if __name__=='__main__':main()

"""Flatten paired replay coverage, clock, memory, and latency metrics for reporting."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics


def mean(x):
    return statistics.fmean(x) if x else None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dir',type=Path)
    args=ap.parse_args(); folder=args.dir.resolve(); s=json.loads((folder/'summary.json').read_text())
    both=s.get('arms',['eager','triton_fp32'])
    by_stage={}
    stages=[('service','matching_services_ms'),('scheduled_window_end','matching_close_to_publication_ms'),('scheduled_watermark','matching_watermark_to_publication_ms')]
    if s.get('comparison')=='frontend':
        stages.append(('frontend','matching_frontend_wall_ms'))
    for field,source in stages:
        rows=[r[source] for p in s['pairs'] for r in p['paired_descriptors']]
        means={v:mean([r[v] for r in rows]) for v in both}
        by_stage[field]={'matched_completions':len(rows),'mean_ms':means,
                         'paired_speedup_ratio_of_means':means[both[0]]/means[both[1]] if rows else None}
    folders=s['pairs']; misc={}
    for v in both:
        rs=[p['runs'][v] for p in folders]
        memory={key:{'min':min(r['memory_bytes'][key] for r in rs),'max':max(r['memory_bytes'][key] for r in rs)}
                for key in rs[0]['memory_bytes']}
        inits=[r['initialization']['total_init_wall_ms'] for r in rs]
        errs=[k['max_abs_descriptor_delta'] for r in rs for k in r['vs_unpaced_same_backend']]
        misc[v]={'memory_ranges_bytes':memory,'initialization_mean_ms':mean(inits),
                 'source_release_delay_after_child_launch_ms':mean([r['observed_ready_after_child_launch_ms'] for r in rs]),
                 'all_completions_checked_against_unpaced':all(len(r['vs_unpaced_same_backend'])==r['n_descriptors'] for r in rs),
                 'producer_max_delivery_lag_ms':max(r['producer_frame_completion_lateness_ms']['max'] for r in rs),
                 'producer_mean_delivery_lag_ms':mean([r['producer_frame_completion_lateness_ms']['mean'] for r in rs]),
                 'same_backend_max_abs_error_vs_unpaced':max(errs,default=None),
                 'queue_peaks':{key:max(r['queue_metrics'][key] for r in rs) for key in rs[0]['queue_metrics']},
                 'before_last_frame':sum(r['before_final_frame_deadline'] for r in rs)}
    result={'matched_only':by_stage,'conditions':misc,
            'cross_backend_max_descriptor_abs_delta':max((r['max_abs_descriptor_delta'] for p in s['pairs'] for r in p['paired_descriptors']),default=None),
            'cross_backend_same_top1_count':sum(r['both_same_top1'] for p in s['pairs'] for r in p['paired_descriptors'])}
    (folder/'matched_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    metrics=s['pooled'][both[0]]['pooled_window_latencies_ms']
    with (folder/'stages.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['stage','backend','observations','n_distinct_completed_queries','mean_ms','p50_ms','p95_ms','max_ms'])
        for field in metrics:
            for v in both:
                p=s['pooled'][v];d=p['pooled_window_latencies_ms'][field]
                w.writerow([field,v,d['n'],len(p['unique_completed_ids']),*(d.get(k) for k in ('mean','p50','p95','max'))])
    print(json.dumps(result))


if __name__=='__main__':
    main()

"""Evaluate global-only EventGeM place retrieval for one preselected traversal pair."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


KS = (1, 5, 10)
EARTH_RADIUS_M = 6_371_008.8


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fraction(count, total):
    return {'count': int(count), 'denominator': int(total),
            'fraction': float(count / total) if total else None}


def distribution(values):
    if not values:
        return {'count': 0}
    percentiles = np.percentile(values, [0, 25, 50, 75, 90, 95, 100])
    return {'count': len(values), **dict(zip(
        ('min', 'p25', 'median', 'p75', 'p90', 'p95', 'max'), map(float, percentiles)))}


def distances_m(query, gallery_coords):
    """Great-circle distances from one window midpoint to the gallery, in metres."""
    query_lat, query_lon = np.radians([query['lat'], query['lon']])
    lat, lon = np.radians(gallery_coords).T
    a = np.sin((lat - query_lat) / 2) ** 2
    a += np.cos(query_lat) * np.cos(lat) * np.sin((lon - query_lon) / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def independent_inputs(selection, gallery_name, query_name):
    if gallery_name == query_name:
        raise ValueError('Expected separate gallery and query traversals')
    windows = selection['windows']
    seen = set()
    for w in windows:
        ident = w['id']
        if not isinstance(ident, str) or not ident or ident in seen:
            raise ValueError(f'Invalid or duplicate window ID: {ident!r}')
        seen.add(ident)
        if w['traversal'] not in (gallery_name, query_name):
            raise ValueError(f'Unexpected traversal for {ident}: {w["traversal"]}')
        if not (-90 <= w['lat'] <= 90 and -180 <= w['lon'] <= 180):
            raise ValueError(f'Invalid GPS coordinate for {ident}')
        expected_role = 'reference' if w['traversal'] == gallery_name else 'query'
        if w.get('role', expected_role) != expected_role:
            raise ValueError(f'Traversal and role disagree for {ident}')
        if w['end_us'] <= w['start_us']:
            raise ValueError(f'Invalid window bounds for {ident}')
        center = w.get('mid_us', (w['start_us'] + w['end_us']) // 2)
        if not w['start_us'] <= center < w['end_us']:
            raise ValueError(f'Midpoint outside window for {ident}')
    gallery = sorted((w for w in windows if w['traversal'] == gallery_name), key=lambda w: w['id'])
    queries = sorted((w for w in windows if w['traversal'] == query_name), key=lambda w: (w['start_us'], w['id']))
    if not gallery or not queries:
        raise ValueError('Need at least one gallery window and one query window')
    return gallery, queries


def load_vectors(path, windows, selection_sha256):
    with np.load(path, allow_pickle=False) as raw:
        metadata = {'descriptor_stage': 'post_residual_head_l2', 'metric': 'inner_product_descending',
                    'selection_sha256': selection_sha256}
        for field, expected in metadata.items():
            scalar = raw[field].item() if field in raw else None
            if isinstance(scalar, bytes):
                scalar = scalar.decode('utf-8')
            if scalar != expected:
                raise ValueError(f'Archive metadata mismatch: {field}')
        ids, vectors = raw['ids'], raw['vectors']
    if ids.ndim != 1 or ids.dtype.kind not in 'SU':
        raise ValueError('ids must be a one-dimensional array of UTF-8 bytes or strings')
    keys = [x.decode('utf-8') if isinstance(x, bytes) else str(x) for x in ids.tolist()]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate descriptor IDs')
    if vectors.shape != (len(keys), 2048) or vectors.dtype != np.float32:
        raise ValueError(f'Expected {len(keys)} × 2048 FP32 vectors, got {vectors.shape} {vectors.dtype}')
    idx = {k: i for i, k in enumerate(keys)}
    extra = set(keys) - {w['id'] for w in windows}
    if extra:
        raise ValueError(f'Descriptor IDs outside selection: {sorted(extra)[:10]}')
    usable, invalid = {}, {}
    for w in windows:
        ident = w['id']
        if ident not in idx:
            invalid[ident] = 'missing'
            continue
        row = vectors[idx[ident]]
        if not np.isfinite(row).all():
            invalid[ident] = 'nonfinite'
            continue
        norm = np.linalg.norm(row.astype(np.float64))
        if abs(norm - 1.0) > 2e-4:
            invalid[ident] = 'zero' if norm == 0 else 'nonunit'
            continue
        usable[ident] = row
    return usable, invalid


def check_labels(selection, query, actual):
    declared = []
    if 'positive_ids' in query:
        declared.append(query['positive_ids'])
    labels = selection.get('positive_ids')
    if isinstance(labels, dict):
        declared.append(labels[query['id']])
    elif isinstance(labels, list):
        if sum(w['traversal'] == query['traversal'] for w in selection['windows']) != 1:
            raise ValueError('A shared list of positive_ids is ambiguous for multiple queries')
        declared.append(labels)
    for value in declared:
        if not isinstance(value, list) or len(set(value)) != len(value) or set(value) != set(actual):
            raise ValueError(f'Declared positive_ids disagree with GPS radius for {query["id"]}')


def evaluate(selection, descriptor_path, gallery_name, query_name, block_seconds, ranking_depth, selection_sha256):
    thresholds = selection.get('thresholds', selection)
    radius = float(thresholds['positive_radius_m'])
    if thresholds.get('near_incorrect_outer_m', 2 * radius) != 2 * radius:
        raise ValueError('Expected the near-negative band to end at 140 m')
    if radius != 70 or not np.isfinite(block_seconds) or block_seconds <= 0 or ranking_depth < 0:
        raise ValueError('Expected a 70 m label radius, a positive time block, and nonnegative ranking depth')
    gallery, queries = independent_inputs(selection, gallery_name, query_name)
    usable, invalid = load_vectors(descriptor_path, gallery + queries, selection_sha256)
    gids = np.asarray([w['id'] for w in gallery])
    coords = np.array([[w['lat'], w['lon']] for w in gallery], dtype=np.float64)
    rows = np.asarray([i for i, ident in enumerate(gids) if ident in usable], dtype=int)
    bank = np.stack([usable[gids[i]] for i in rows]) if len(rows) else np.empty((0, 2048), np.float32)
    out = []
    for query in queries:
        qid = query['id']
        dist = distances_m(query, coords)
        positive = dist <= radius
        pos_ids = gids[positive].tolist()
        check_labels(selection, query, pos_ids)
        entry = {'id': qid, 'start_us': query['start_us'], 'positive_ids': pos_ids,
                 'gps_evaluable': bool(pos_ids), 'invalid_query_descriptor': invalid.get(qid),
                 'gallery_positive_descriptors_available': int(positive[rows].sum()),
                 'ranked': [], 'positive_ranks': [], 'top1_error_m': None,
                 'highest_scoring_incorrect': None, 'geographically_nearest_negative': None,
                 'near_negative_count': int(((dist > radius) & (dist <= 2 * radius)).sum()),
                 'hit': {str(k): False for k in KS}}
        neg = np.flatnonzero(~positive)
        if len(neg):
            j = neg[np.argmin(dist[neg])]
            entry['geographically_nearest_negative'] = {'id': str(gids[j]), 'gps_distance_m': float(dist[j])}
        if qid in usable and len(rows):
            scores = bank @ usable[qid]
            # Bank rows already follow canonical ID order for stable ties.
            order = np.argsort(-scores, kind='stable')
            ranked_rows = rows[order]
            flags = positive[ranked_rows]
            entry['positive_ranks'] = (np.flatnonzero(flags) + 1).tolist()
            entry['top1_error_m'] = float(dist[ranked_rows[0]])
            entry['hit'] = {str(k): bool(flags[:k].any()) for k in KS}

            def result(rank_index):
                j = ranked_rows[rank_index]
                return {'id': str(gids[j]), 'rank': int(rank_index + 1),
                        'score': float(scores[order[rank_index]]), 'gps_distance_m': float(dist[j]),
                        'within_radius': bool(positive[j])}

            entry['ranked'] = [result(j) for j in range(min(ranking_depth or len(rows), len(rows)))]
            incorrect = np.flatnonzero(~flags)
            if len(incorrect):
                entry['highest_scoring_incorrect'] = result(incorrect[0])
        out.append(entry)

    valid = [q for q in out if q['gps_evaluable']]
    if 'no_positive_query_ids' in selection:
        if set(selection['no_positive_query_ids']) != {q['id'] for q in out if not q['gps_evaluable']}:
            raise ValueError('Declared uncovered queries disagree with independent GPS labels')
    def scheduled(traversal, n_selected):
        metadata = selection.get('traversals', {}).get(traversal, {})
        omitted = metadata.get('missing_scheduled', [])
        count = metadata.get('count_scheduled', n_selected)
        if metadata.get('count_selected', n_selected) != n_selected or count != n_selected + len(omitted):
            raise ValueError(f'Selection counts disagree for {traversal}')
        return {'scheduled': count, 'omitted_before_inference': omitted,
                'omitted_before_inference_count': len(omitted)}
    query_schedule = scheduled(query_name, len(out))
    gallery_schedule = scheduled(gallery_name, len(gallery))
    def recall(records):
        return {str(k): fraction(sum(q['hit'][str(k)] for q in records), len(records)) for k in KS}
    def near(q):
        candidate = q['highest_scoring_incorrect']
        return candidate is not None and radius < candidate['gps_distance_m'] <= 2 * radius
    misses = [q for q in valid if not q['hit']['1']]
    near_misses = sum(q['top1_error_m'] is not None and radius < q['top1_error_m'] <= 2 * radius for q in misses)
    blocks = defaultdict(list)
    origin = queries[0]['start_us']
    for q in valid:
        blocks[int((q['start_us'] - origin) / (block_seconds * 1e6))].append(q)
    block_rates = {index: recall(records) for index, records in sorted(blocks.items())}
    return {
        'protocol': {'query': query_name, 'gallery': gallery_name, 'stage': 'global post-head',
                     'score': 'FP32 dot, higher is better; ties sort by window ID',
                     'earth_radius_m': EARTH_RADIUS_M, 'positive_radius_m_inclusive': radius,
                     'ranking_depth': ranking_depth or 'all', 'unit_norm_atol': 2e-4,
                     'recall_denominator': 'All selected queries with any GPS positive in the selected gallery; missing/invalid descriptors count as misses.'},
        'gallery': {**gallery_schedule, 'selected': len(gallery), 'usable': len(rows),
                    'invalid_descriptors': {k: invalid[k] for k in gids if k in invalid}},
        'queries': {**query_schedule, 'attempted': len(out), 'gps_evaluable': len(valid),
                    'excluded_no_geographic_positive': len(out) - len(valid),
                    'invalid_descriptor_counts': dict(Counter(q['invalid_query_descriptor'] for q in out if q['invalid_query_descriptor'])),
                    'gps_evaluable_without_usable_positive': sum(not q['gallery_positive_descriptors_available'] for q in valid)},
        'recall_at_k': recall(valid), 'hits_over_all_attempted': recall(out),
        'hits_over_all_scheduled': {str(k): fraction(sum(q['hit'][str(k)] for q in out), query_schedule['scheduled']) for k in KS},
        'top1_error_m_gps_evaluable_with_prediction': distribution([q['top1_error_m'] for q in valid if q['top1_error_m'] is not None]),
        'top1_error_m_all_with_prediction': distribution([q['top1_error_m'] for q in out if q['top1_error_m'] is not None]),
        'near_negative_diagnostics': {'band_m': '(70,140]',
            'highest_scoring_incorrect_in_band_over_all_attempted': fraction(sum(near(q) for q in out), len(out)),
            'highest_scoring_incorrect_in_band_over_gps_evaluable': fraction(sum(near(q) for q in valid), len(valid)),
            'gps_evaluable_top1_misses_in_band_over_all_attempted': fraction(near_misses, len(out)),
            'gps_evaluable_top1_misses_in_band_over_misses': fraction(near_misses, len(misses))},
        'time_blocks': {'seconds': block_seconds, 'origin_us': origin, 'by_nonempty_block': block_rates,
                        'range_of_observed_block_recall': {str(k): distribution([v[str(k)]['fraction'] for v in block_rates.values()]) for k in KS},
                        'interpretation': 'Descriptive variation across observed route segments. Neighboring windows share places; this range is not a population confidence interval.'},
        'per_query': out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('selection', 'descriptors', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--gallery', default='sunset2')
    ap.add_argument('--query', default='morning')
    ap.add_argument('--block-seconds', type=float, default=60)
    ap.add_argument('--ranking-depth', type=int, default=0, help='Ranks to retain per query (0 = all).')
    args = ap.parse_args()
    if args.output.resolve() in {args.selection.resolve(), args.descriptors.resolve()}:
        ap.error('The output path must differ from both inputs')
    selection_bytes = args.selection.read_bytes()
    selection_hash = hashlib.sha256(selection_bytes).hexdigest()
    result = evaluate(json.loads(selection_bytes), args.descriptors,
                      args.gallery, args.query, args.block_seconds, args.ranking_depth, selection_hash)
    result['inputs'] = {name: {'path': str(p.resolve()), 'sha256': file_hash(p)}
                        for name, p in [('selection', args.selection), ('descriptors', args.descriptors)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=args.output.parent, delete=False) as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(args.output)
    print(json.dumps({'queries': result['queries'], 'recall_at_k': result['recall_at_k']}, indent=2))


if __name__ == '__main__':
    main()

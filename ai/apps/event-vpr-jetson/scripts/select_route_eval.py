"""Freeze a clock-defined Brisbane route evaluation from positions alone."""
import hashlib
import json
from datetime import datetime, timezone
from functools import reduce
from operator import xor
from pathlib import Path

from select_geo_fixture import coordinate, distance

ROOT = Path(__file__).resolve().parents[1]
ALIGN = ROOT / 'data/brisbane_alignment'
OUT = ROOT / 'data/route_eval'
DAY_US = 86_400_000_000
SECOND_US = 1_000_000
HALF_WINDOW_US = 25_000
N_QUERY_TARGETS = 100

# Published event-clock times of first frame of the corresponding consumer video.
# The original GPS timestamps are relative to their first sentence, including fixes
# while the car is stopped. The processed mirror's epoch is not used.
ORIGIN = {'sunset2': 1587540271650000, 'morning': 1588029265730000}
NMEA = {'sunset2': ALIGN / '20200422_172431-sunset2_concat.nmea',
        'morning': OUT / '20200428_091154-morning_concat.nmea'}
DATASET_REV = 'ab90aa3be7c2251c5296dd84656e5e22080fdb2e'
EVENT_NAMES = {'sunset2': 'dvs_vpr_2020-04-22-17-24-21.bag',
               'morning': 'dvs_vpr_2020-04-28-09-14-11.bag'}
URL = 'https://huggingface.co/datasets/TobiasRobotics/brisbane-event-vpr/resolve/'


def read_rmc(label):
    rows, invalid = {}, []
    lines = NMEA[label].read_text().splitlines()
    first_stamp = None
    for n, raw in enumerate(lines):
        if not raw.startswith('$GPRMC,'):
            continue
        body, checksum = raw[1:].split('*')
        if reduce(xor, body.encode('ascii'), 0) != int(checksum, 16):
            raise ValueError(f'Bad RMC checksum in {label} at line {n+1}')
        f = body.split(',')
        stamp = datetime.strptime(f[9] + ' ' + f[1], '%d%m%y %H%M%S.%f').replace(tzinfo=timezone.utc)
        if first_stamp is None:
            if n != 0:
                raise ValueError('Original GPS origin must be checked against the first NMEA sentence')
            first_stamp = stamp
        dt = stamp - first_stamp
        delta = dt.days * DAY_US + dt.seconds * SECOND_US + dt.microseconds
        if delta % SECOND_US:
            raise ValueError('Protocol assumes fixes on integer seconds')
        if f[2] != 'A':
            invalid.append(delta // SECOND_US)
            continue
        if f[4] not in ('N', 'S') or f[6] not in ('E', 'W'):
            raise ValueError('Invalid RMC coordinate hemispheres')
        sec = delta // SECOND_US
        if rows and sec <= next(reversed(rows)):
            raise ValueError('Ambiguous, duplicate, or nonmonotonic fix timestamp')
        rows[sec] = dict(mid_us=ORIGIN[label]+delta,
                         nmea_utc=stamp.isoformat().replace('+00:00', 'Z'),
                         lat=coordinate(f[3], f[4]), lon=coordinate(f[5], f[6]),
                         original_nmea_line=n+1)
    if 0 not in rows or len(rows) < N_QUERY_TARGETS:
        raise ValueError('Insufficient original GPS coverage')
    return rows, invalid


def select(label, role):
    rows, invalid = read_rmc(label)
    duration = max(rows)
    # Bound all windows to GPS coverage, preserving both route ends to within 2 s.
    # Query positions are rounded half-up from exactly evenly spaced times;
    # fixing the clock grid before GPS lookup prevents replacements at missing fixes.
    if role == 'reference':
        schedule = list(range(1, duration, 2))
    else:
        d = N_QUERY_TARGETS-1
        schedule = [1 + (2*i*(duration-2) + d)//(2*d) for i in range(N_QUERY_TARGETS)]
    assert len(set(schedule)) == len(schedule)
    windows, missing = [], []
    for i, s in enumerate(schedule):
        ident = ('r' if role == 'reference' else 'q') + f'{i:04d}'
        if s not in rows:
            missing.append(dict(id=ident, elapsed_s=s, mid_us=ORIGIN[label]+s*SECOND_US,
                                reason='missing valid GPS fix at scheduled second'))
            continue
        fix = rows[s]
        mid = fix['mid_us']
        windows.append(dict(id=ident, role=role, traversal=label, elapsed_s=s, **fix,
                            start_us=mid-HALF_WINDOW_US, end_us=mid+HALF_WINDOW_US))
    timeline = list(rows)
    summary = dict(role=role, valid_original_gps_fixes=len(rows), first_gps=rows[0]['nmea_utc'],
                   last_gps=rows[duration]['nmea_utc'], gps_span_s=duration,
                   event_clock_gps_origin_us=ORIGIN[label], count_scheduled=len(schedule),
                   count_selected=len(windows), missing_scheduled=missing, invalid_rmc_seconds=invalid,
                   all_missing_fix_seconds=[s for s in range(duration+1) if s not in rows],
                   largest_fix_interval_s=max(b-a for a,b in zip(timeline,timeline[1:])),
                   nmea_source=NMEA[label].name, nmea_sha256=hashlib.sha256(NMEA[label].read_bytes()).hexdigest(),
                   source_event_bag=URL + DATASET_REV + '/' + EVENT_NAMES[label])
    return windows, summary


def main():
    refs, ref_summary = select('sunset2', 'reference')
    queries, query_summary = select('morning', 'query')
    for q in queries:
        ranked = sorted((distance(q, r),r['id']) for r in refs)
        incorrect = [(d,rid) for d,rid in ranked if d>70.0]
        near_miss = [(d,rid) for d,rid in incorrect if d<=140.0]
        q.update(positive_ids=[rid for d,rid in ranked if d<=70.0],
                 nearest_reference_id=ranked[0][1], nearest_reference_distance_m=ranked[0][0],
                 nearest_incorrect_id=incorrect[0][1] if incorrect else None,
                 nearest_incorrect_distance_m=incorrect[0][0] if incorrect else None,
                 distractors_70_to_140m=len(near_miss))
    doc = dict(schema_version=1, experiment='route_eval_morning_v1',
               split_roles={'development':'Sunset1 earlier pilot', 'gallery':'Sunset2', 'evaluation':'Morning'},
               selection='Clock-defined per traversal. Reference elapsed seconds 1,3,... strictly before last GPS fix. Query: 100 evenly spaced targets from 1 s to duration-1 s (inclusive); round to whole seconds, half up. Omit and list exact scheduled seconds with missing GPS; no replacements.',
               window_convention='50 ms centered on observed GPS fix; [start_us,end_us) in ROS event microseconds. Recording gaps, extraction failures and empty windows must be reported separately with the same frozen IDs.',
               geographic_rule='All observed gallery fixes at spherical haversine distance <=70 m, radius 6371008.8 m, using original WGS84 latitude/longitude. Includes nonadjacent visits to the same place. Distractors are >70 m and <=140 m. Shortlist-independent labels. No route-progress or temporal filter.',
               gps_mapping='ROS timestamp at first consumer-video frame plus elapsed UTC from first original NMEA record. First sentence is a valid RMC in both originals; use checksum-valid active RMC fixes. No interpolation/extrapolation.',
               clocks_source='https://github.com/Tobias-Fischer/ensemble-event-vpr/blob/fa427842c2d7bf2e3dbcc4faf729519725b95dea/correspondence_event_camera_frame_camera.py',
               gps_source='https://zenodo.org/records/4302805', dataset_revision=DATASET_REV,
               thresholds=dict(positive_radius_m=70.0, near_incorrect_outer_m=140.0),
               traversals={'sunset2':ref_summary,'morning':query_summary},
               no_positive_query_ids=[q['id'] for q in queries if not q['positive_ids']],
               windows=refs+queries)
    out = OUT / 'selection.json'
    encoded = (json.dumps(doc, indent=2, allow_nan=False)+'\n').encode()
    if out.exists() and out.read_bytes()!=encoded:
        raise RuntimeError('Selection already frozen with different contents; version a new protocol')
    out.write_bytes(encoded)
    checksum=hashlib.sha256(encoded).hexdigest()
    (OUT/'selection.sha256').write_text(f'{checksum}  selection.json\n')
    print(f'{len(refs)} selected gallery, {len(queries)} selected queries, {len(doc["no_positive_query_ids"])} no-positive queries')
    print(f'{len(ref_summary["missing_scheduled"])} missing gallery and {len(query_summary["missing_scheduled"])} missing query GPS targets')
    print(f'Near distractors per query: {min(q["distractors_70_to_140m"] for q in queries)} to {max(q["distractors_70_to_140m"] for q in queries)}')

if __name__=='__main__':
    main()

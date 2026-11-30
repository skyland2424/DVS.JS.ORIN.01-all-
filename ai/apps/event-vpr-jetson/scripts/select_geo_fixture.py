"""Preselect event windows using the original Brisbane GPS logs, before scoring."""
import json
import math
from datetime import datetime
from functools import reduce
from operator import xor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPS = ROOT / 'data/brisbane_alignment'
OUTPUT = ROOT / 'data/geo_smoke'
CAMERA_ORIGIN_US = {'sunset1': 1587452582350000, 'sunset2': 1587540271650000}
TOLERANCE_M = 70.0


def coordinate(value, hemisphere):
    degrees, minutes = divmod(float(value), 100)
    return (degrees + minutes / 60) * (-1 if hemisphere in ('S', 'W') else 1)


def fixes(traversal):
    path, = GPS.glob('*-' + traversal + '_concat.nmea')
    result = []
    lines = path.read_text().splitlines()
    for line in lines:
        if not line.startswith('$GPRMC,'):
            continue
        msg, checksum = line[1:].split('*')
        if reduce(xor, msg.encode(), 0) != int(checksum, 16):
            raise ValueError('Invalid RMC checksum')
        fields = msg.split(',')
        stamp = datetime.strptime(fields[9] + fields[1], '%d%m%y%H%M%S.%f')
        if not result:
            # In both pinned original files, the first NMEA line is a valid RMC fix.
            assert line == lines[0] and fields[2] == 'A'
            origin = stamp
        if fields[2] != 'A':
            continue
        delta_us = round((stamp - origin).total_seconds() * 1_000_000)
        result.append(dict(traversal=traversal, nmea_utc=stamp.isoformat()+'Z',
                           mid_us=CAMERA_ORIGIN_US[traversal]+delta_us,
                           lat=coordinate(fields[3], fields[4]), lon=coordinate(fields[5], fields[6])))
    if any(a['mid_us'] >= b['mid_us'] for a,b in zip(result,result[1:])):
        raise ValueError('Nonmonotonic NMEA fix timestamps')
    return result


def distance(a,b):
    dlat = math.radians(b['lat']-a['lat'])
    dlon = math.radians(b['lon']-a['lon'])
    hav = math.sin(dlat/2)**2 + math.cos(math.radians(a['lat']))*math.cos(math.radians(b['lat']))*math.sin(dlon/2)**2
    return 2 * 6371008.8 * math.asin(math.sqrt(hav))


def main():
    ref = fixes('sunset2')
    queries = fixes('sunset1')
    q = next(v for v in queries if v['mid_us'] >= CAMERA_ORIGIN_US['sunset1']+90_000_000)
    # Avoid file boundaries. Every clip midpoint coincides with an observed GPS fix.
    candidates = ref[5:-5]
    pos = min(candidates, key=lambda v: distance(q,v))
    assert distance(q,pos) < 30
    eligible = [v for v in candidates if distance(q,v) >= 200]
    # Spread distractors over the reference traversal and separate them spatially.
    negatives = []
    for i in range(9):
        target = eligible[round(i*(len(eligible)-1)/8)]
        v = min((v for v in eligible if all(distance(v,n)>=100 for n in negatives)),
                key=lambda v: abs(v['mid_us']-target['mid_us']))
        negatives.append(v)
    gallery = sorted([pos,*negatives], key=lambda v:v['mid_us'])
    windows = []
    for i,v in enumerate([*gallery,q]):
        ident = f'r{i:02d}' if i < len(gallery) else 'q00'
        windows.append(dict(id=ident, **v, start_us=v['mid_us']-25000, end_us=v['mid_us']+25000,
                            query_distance_m=distance(q,v)))
    manifest = dict(purpose='single GPS-selected cross-traversal diagnostic',
                    selection='First valid Sunset1 fix at or after 90 s; closest Sunset2 fix plus nine spatially separated distant references',
                    clock_mapping='Published ROS video start plus original NMEA elapsed time; no extrapolation',
                    camera_origin_us=CAMERA_ORIGIN_US, positive_radius_m=TOLERANCE_M, windows=windows,
                    positive_ids=[w['id'] for w in windows[:-1] if w['query_distance_m'] <= TOLERANCE_M])
    assert len(manifest['positive_ids']) == 1
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/'selection.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print([(w['id'],round(w['query_distance_m'],1)) for w in windows])


if __name__ == '__main__':
    main()

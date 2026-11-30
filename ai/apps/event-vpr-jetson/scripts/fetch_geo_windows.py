"""Fetch selected 50-ms Brisbane windows from pinned, uncompressed ROS v2 bags."""
import argparse
import bisect
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
import sys
from urllib.request import Request, urlopen

import eventcv
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data/parity'))
from extract_brisbane import BASE, EVENT, field, parse_header, records

# Immutable file locations and index starts from the ROS bag headers.
BAGS = {
    "sunset1": ("dvs_vpr_2020-04-21-17-03-03", 15070115798, 15072332397, 15630),
    "sunset2": ("dvs_vpr_2020-04-22-17-24-21", 14910594269, 14912674716, 14782),
}
PERIOD_US = 50_000
LIMIT_BYTES = 100 * 1024 ** 2


def clock_us(stamp):
    sec, ns = struct.unpack('<II', stamp)
    return sec * 1_000_000 + ns // 1000


class RangeCache:
    def __init__(self, directory):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        # Includes both one-byte range probes used to establish the source lengths.
        self.used = 2 + sum(p.stat().st_size for pattern in ('*.idx', '*.chunk')
                            for p in directory.glob(pattern))
        self.new_bytes = 0

    def read(self, stem, total, start, end, filename):
        path = self.directory / filename
        size = end - start
        if not path.exists():
            if not 0 < size <= LIMIT_BYTES - self.used:
                raise ValueError(f'100 MiB aggregate range budget exhausted before {filename}')
            req = Request(f'{BASE}/{stem}.bag?start={start}&end={end-1}',
                          headers={'Range': f'bytes={start}-{end-1}'})
            with urlopen(req, timeout=45) as response:
                expected = f'bytes {start}-{end-1}/{total}'
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise ValueError(f'Remote did not return requested range {expected}')
                data = response.read(size + 1)
            if len(data) != size:
                raise ValueError(f'Incomplete download of {filename}')
            temp = path.with_suffix(path.suffix + '.partial')
            temp.write_bytes(data)
            temp.replace(path)
            self.used += size
            self.new_bytes += size
        data = path.read_bytes()
        if len(data) != size:
            raise ValueError(f'Invalid range length in {path}')
        return data


class Bag:
    def __init__(self, name, cache):
        self.stem, self.index_pos, self.total, chunks = BAGS[name]
        self.cache = cache
        tail = cache.read(self.stem, self.total, self.index_pos, self.total, self.stem + '.idx')
        self.index_sha256 = sha256(tail).hexdigest()
        self.starts, self.positions = [], []
        self.conn = None
        for h, data in records(io.BytesIO(tail)):
            if h['op'] == b'\x07' and h['topic'] == b'/dvs/events':
                if self.conn is not None or parse_header(data)['type'] != b'dvs_msgs/EventArray':
                    raise ValueError('Unexpected event connection')
                self.conn = h['conn']
            elif h['op'] == b'\x06':
                self.starts.append(clock_us(h['start_time']))
                self.positions.append(int.from_bytes(h['chunk_pos'], 'little'))
        if (self.conn is None or len(self.starts) != chunks or
                self.starts != sorted(self.starts) or self.positions != sorted(set(self.positions))):
            raise ValueError('Invalid ROS bag index')
        self.positions.append(self.index_pos)

    def read_events(self, i):
        if i < 0 or i >= len(self.starts):
            raise ValueError('Requested interval outside event stream')
        start, end = self.positions[i:i + 2]
        data = self.cache.read(self.stem, self.total, start, end, f'{self.stem}-{i}.chunk')
        io_buffer = io.BytesIO(data)
        h = parse_header(field(io_buffer))
        if h['op'] != b'\x05' or h['compression'] != b'none':
            raise ValueError('Expected an uncompressed ROS chunk')
        events = []
        for h, msg in records(io.BytesIO(field(io_buffer))):
            if h['op'] != b'\x02' or h['conn'] != self.conn:
                continue
            pos = 16 + struct.unpack_from('<I', msg, 12)[0]
            height, width, n = struct.unpack_from('<III', msg, pos)
            if (width, height) != (346, 260) or len(msg) != pos + 12 + EVENT.itemsize * n:
                raise ValueError('Unexpected event array layout')
            events.append(np.frombuffer(msg, dtype=EVENT, offset=pos + 12))
        array = np.concatenate(events) if events else np.empty(0, dtype=EVENT)
        times = array['sec'].astype(np.int64) * 1_000_000 + array['ns'] // 1000
        if np.any(times[1:] < times[:-1]):
            raise ValueError(f'Nonmonotone event stream in {self.stem} chunk {i}')
        return array, times

    def window(self, start, stop, *, allow_empty=False):
        # The index uses ROS message arrival, not the per-event optical clock.
        # Locate by arrival; then widen in both directions until genuine EVENT
        # timestamps straddle the entire selected interval.
        i = max(0, bisect.bisect_right(self.starts, start) - 1)
        first = last = i
        buffers = [self.read_events(i)]
        while not len(buffers[0][1]) or buffers[0][1][0] >= start:
            first -= 1
            buffers.insert(0, self.read_events(first))
        while not len(buffers[-1][1]) or buffers[-1][1][-1] < stop:
            last += 1
            buffers.append(self.read_events(last))
        events = np.concatenate([a for a, _ in buffers])
        times = np.concatenate([t for _, t in buffers])
        if np.any(times[1:] < times[:-1]):
            raise ValueError('Events out of order across adjacent chunks')
        lo, hi = times.searchsorted((start, stop))
        if lo == hi and not allow_empty:
            raise ValueError('Selected interval has zero events')
        return events[lo:hi], times[lo:hi], {
            'first_chunk': first, 'last_chunk': last,
            'file_bytes_start': self.positions[first], 'file_bytes_end_exclusive': self.positions[last + 1],
            'bracket_previous_us': int(times[lo-1]), 'bracket_next_us': int(times[hi]),
        }


def write_window(folder, spec, bag, *, allow_empty=False):
    start, stop = spec['start_us'], spec['end_us']
    events, times, bracket = bag.window(start, stop, allow_empty=allow_empty)
    if np.any(events['x'] >= 346) or np.any(events['y'] >= 260) or np.any(events['p'] > 1):
        raise ValueError('Invalid event coordinates or polarity')
    path = folder / (spec['id'] + '.hdf5')
    temp = folder / (spec['id'] + '.partial.hdf5')
    with h5py.File(temp, 'w') as h5:
        h5.attrs.update(width=np.uint64(346), height=np.uint64(260), timestamp_scale_ms=0.001,
                        selected_start_us=np.int64(start), selected_end_us_exclusive=np.int64(stop))
        group = h5.create_group('events')
        group.create_dataset('t', data=times)
        for key in ('x','y','p'):
            group.create_dataset(key, data=events[key])
    status = 'no_evidence_zero_events'
    surface_shape = None
    if len(times):
        reader = eventcv.open(str(temp), repr='mcts', dt_ms=50, offset=start/1000.,
                              hot_pixel_filter=True, sensor_size=(346,260), time_unit='us')
        if reader.n_slices != 1:
            raise ValueError(f'EventCV reports {reader.n_slices} slices for {path}')
        surface = reader.slice(0).numpy()
        if not np.isfinite(surface).all():
            raise ValueError(f'EventCV returned nonfinite MCTS for {path}')
        if not surface.any() and not allow_empty:
            raise ValueError(f'EventCV returned a blank MCTS for {path}')
        status = 'ok' if surface.any() else 'no_evidence_blank_surface'
        surface_shape = list(surface.shape)
    temp.replace(path)
    return {**spec, **bracket, 'events': len(times), 'first_event_us': int(times[0]) if len(times) else None,
            'last_event_us': int(times[-1]) if len(times) else None, 'source': f'{BASE}/{bag.stem}.bag',
            'ros_index_sha256': bag.index_sha256, 'mcts_shape': surface_shape, 'status': status,
            'hdf5_sha256': sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True, type=Path)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/escal-geo-index'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())['windows']
    ids = set()
    for row in selection:
        label = row['id']
        if (not re.fullmatch('[A-Za-z0-9_-]+', label) or label in ids or row['traversal'] not in BAGS or
                type(row['start_us']) is not int or type(row['end_us']) is not int or
                row['end_us'] - row['start_us'] != PERIOD_US):
            raise ValueError(f'Invalid window specification: {row}')
        ids.add(label)
    cache = RangeCache(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    bags = {traversal: Bag(traversal, cache) for traversal in sorted({s['traversal'] for s in selection})}
    output = []
    for spec in selection:
        result = write_window(args.out, spec, bags[spec['traversal']])
        output.append(result)
        print(f"{spec['id']}: {result['events']} events, cumulative bytes={cache.used}", flush=True)
    (args.out / 'range-manifest.json').write_text(json.dumps({
        'windows': output, 'downloaded_bytes_this_invocation': cache.new_bytes,
        'aggregate_remote_bytes_including_indexes': cache.used,
        'hot_pixel_filter_scope': 'each selected 50 ms clip',
        'timestamp_unit': 'original ROS event seconds/ns floored to integer microseconds',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()

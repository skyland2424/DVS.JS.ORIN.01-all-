"""Materialize the frozen route selection, caching bounded ranges of pinned ROS bags."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fetch_geo_windows import BAGS, BASE, Bag, PERIOD_US, write_window

BAGS['morning'] = ('dvs_vpr_2020-04-28-09-14-11', 12525946168, 12527836571, 13303)
# Reserve 512 MiB of the overall 5 GiB plan for prior inputs, models, dependencies
# and metadata. The data cap is conservative: requests that fail still count.
MAX_RANGE_BYTES = 4608 * 1024**2


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


class Cache:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.locks = {}
        self.ledger = directory / 'route-request-ledger.json'
        if self.ledger.exists():
            self.used = json.loads(self.ledger.read_text())['reserved_bytes']
        else:
            self.used = 514 + sum(p.stat().st_size for ext in ('*.idx', '*.chunk')
                                  for p in directory.glob(ext))
        self.initial_bytes = self.used

    def reserve(self, size):
        with self.lock:
            if not 0 < size <= MAX_RANGE_BYTES - self.used:
                raise RuntimeError('Range request would exceed the route transfer budget')
            self.used += size
            save_json(self.ledger, {'reserved_bytes': self.used})

    def read(self, stem, total, start, end, name):
        with self.lock:
            key_lock = self.locks.setdefault(name, threading.Lock())
        size = end - start
        path = self.directory / name
        with key_lock:
            if path.exists():
                data = path.read_bytes()
                if len(data) != size:
                    raise ValueError(f'Invalid cached range length: {name}')
                return data
            for attempt in range(5):
                self.reserve(size)
                req = Request(f'{BASE}/{stem}.bag?start={start}&end={end-1}',
                              headers={'Range':f'bytes={start}-{end-1}'})
                try:
                    with urlopen(req,timeout=40) as r:
                        if r.status != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end-1}/{total}':
                            raise ValueError(f'Range unsupported: {name}')
                        data = r.read(size+1)
                    if len(data) != size:
                        raise OSError(f'Short range response: {name}')
                except HTTPError as e:
                    if attempt==4 or e.code not in (408,425,429,500,502,503,504):
                        raise
                    retry_after = e.headers.get('Retry-After','0')
                    time.sleep(max(2**attempt, min(60, int(retry_after) if retry_after.isdigit() else 0)))
                    continue
                except (TimeoutError, URLError, OSError):
                    if attempt==4: raise
                    time.sleep(2**attempt)
                    continue
                temp = path.with_suffix('.partial')
                temp.write_bytes(data)
                temp.replace(path)
                return data


def acquire(window, out, cache_dir, bag):
    record = cache_dir / (window['id'] + '.json')
    h5 = out / (window['id'] + '.hdf5')
    if record.exists() and h5.exists():
        old = json.loads(record.read_text())
        if (all(old.get(k)==v for k,v in window.items())
                and sha256(h5.read_bytes()).hexdigest()==old['hdf5_sha256']):
            return old
        raise ValueError(f"Existing output differs from selection: {window['id']}")
    result = write_window(out, window, bag, allow_empty=True)
    save_json(record, result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selection', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--cache', type=Path, default=Path('/tmp/escal-geo-index'))
    ap.add_argument('--workers', type=int, default=8, choices=range(1,17))
    args=ap.parse_args()
    windows=json.loads(args.selection.read_text())['windows']
    ids=set()
    for w in windows:
        label=w['id']
        if (not re.fullmatch('[A-Za-z0-9_-]+',label) or label in ids
                or w['traversal'] not in ('sunset2','morning') or type(w['start_us']) is not int
                or type(w['end_us']) is not int or w['end_us']-w['start_us']!=PERIOD_US):
            raise ValueError(f'Invalid selection: {w}')
        ids.add(label)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    state=out.parent / 'window_provenance'
    state.mkdir(exist_ok=True)
    cache=Cache(args.cache)
    bags={key:Bag(key,cache) for key in sorted({w['traversal'] for w in windows})}
    results={}
    failures={}
    started=time.monotonic()
    # Interleave traversals to validate the query clock early and allow incremental scoring.
    ordered=[w for w in windows if w['traversal']=='morning'][:1]+windows
    ordered=list({w['id']:w for w in ordered}.values())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(acquire,w,out,state,bags[w['traversal']]):w['id'] for w in ordered}
        for i,f in enumerate(as_completed(pending),start=1):
            label=pending[f]
            try:
                results[label]=f.result()
            except Exception as e:
                failures[label]=f'{type(e).__name__}: {e}'
                print(f'FAILED {label}: {failures[label]}', flush=True)
            if i==1 or i%20==0 or i==len(windows):
                print(f'{len(results)}/{len(windows)} valid, {len(failures)} failures, '
                      f'{cache.used/1024**2:.1f} MiB reserved, {time.monotonic()-started:.1f}s',flush=True)
    save_json(out / 'range-manifest.json', {
        'selection':str(args.selection.resolve()),
        'selection_sha256':sha256(args.selection.read_bytes()).hexdigest(),
        'windows':[results[w['id']] for w in windows if w['id'] in results],
        'failures':failures, 'reserved_bytes_this_invocation':cache.used-cache.initial_bytes,
        'aggregate_range_bytes_reserved_including_indexes_and_retries':cache.used,
        'hot_pixel_filter_scope':'each selected 50 ms clip',
        'timestamp_unit':'original ROS event seconds/ns floored to integer microseconds',
    })
    if failures:
        raise SystemExit('At least one selected window is missing; inspect failures before scoring.')


if __name__=='__main__':
    main()

"""Window decoded NRV frames on host monotonic availability and construct MCTS."""
from collections import Counter
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct
import time

import eventcv
import numpy as np

HEADER = struct.Struct('<QQQIIII')
GROUP = np.dtype([('x','<u2'),('y','<u2'),('mask','u1'),('polarity','u1')])
WINDOW_NS = 50_000_000
STRIDE_NS = 100_000_000
# Each group's mask represents at most eight events. Refuse oversize jobs rather than
# letting pathological activity assemble unbounded arrays or silently truncate a window.
MAX_GROUPS_PER_WINDOW = 250_000
MAX_FRAMES_PER_WINDOW = 4096
MAX_GROUPS_PER_FRAME = 960 * 90 * 2  # one group for each polarity per 8-pixel block
SENSOR_WRAP_US = (2**22) * 1000
POPCOUNT = np.array([i.bit_count() for i in range(256)],dtype=np.uint8)


@dataclass
class Frame:
    ordinal: int
    ready: int
    raw_index: int
    sensor: int
    period: int
    discontinuous: int
    segment: int
    data: bytes
    count: int


def records(path, live=False, timeout=240, completion='complete.json'):
    """A writer may have flushed only the header; wait for all group bytes."""
    path=Path(path); end_marker=path.parent/completion; deadline=time.monotonic()+timeout
    while not path.exists():
        if not live or time.monotonic()>deadline: raise FileNotFoundError(path)
        time.sleep(.005)
    with path.open('rb') as f:
        def read(n,allow_eof=False):
            nonlocal deadline
            buf=f.read(n)
            while len(buf)<n:
                if live and not end_marker.exists() and time.monotonic()<deadline:
                    time.sleep(.001); buf+=f.read(n-len(buf))
                    continue
                # Closing marker may have appeared after the last EOF.
                buf+=f.read(n-len(buf))
                if len(buf)==n:break
                if not buf and allow_eof and (not live or end_marker.exists()):return None
                raise ValueError('Truncated record or writer inactivity timeout')
            deadline=time.monotonic()+timeout
            return buf
        i=0
        while True:
            h=read(HEADER.size,allow_eof=True)
            if h is None:return
            ready,raw,sensor,period,n,disc,seg=HEADER.unpack(h)
            if not ready or n>MAX_GROUPS_PER_FRAME or disc not in (0,1):
                raise ValueError(f'Invalid decoded header in frame {i}')
            data=read(n*GROUP.itemsize)
            yield Frame(i,ready,raw,sensor,period,disc,seg,data,n)
            i+=1


@dataclass
class Window:
    index: int
    start: int
    frames: list = field(default_factory=list)
    count: int = 0
    nframes: int = 0
    reasons: set = field(default_factory=set)
    digest: object = field(default_factory=hashlib.sha256)
    build_ns: int = 0
    watermark: int = 0
    queued_ns: int = 0

    @property
    def end(self):return self.start+WINDOW_NS

    def add(self,fr):
        self.count+=fr.count;self.nframes+=1
        self.digest.update(struct.pack('<QQQQIII',fr.ordinal,fr.ready,fr.raw_index,fr.sensor,fr.period,fr.segment,fr.discontinuous))
        self.digest.update(fr.data)
        if self.count>MAX_GROUPS_PER_WINDOW or self.nframes>MAX_FRAMES_PER_WINDOW:
            self.reasons.add('window_resource_cap')
            self.frames.clear()
        elif 'window_resource_cap' not in self.reasons:
            self.frames.append(fr)


class WindowBuilder:
    def __init__(self):
        self.origin=None
        self.cur=None
        self.prev=None
        self.stats=Counter()
        self.stream_hash=hashlib.sha256()

    def feed(self,frame):
        if self.origin is None:
            self.origin=frame.ready;self.cur=Window(0,self.origin)
        prev=self.prev
        if prev is not None and (frame.ready<prev.ready or frame.raw_index<prev.raw_index):
            raise ValueError('Host frame arrival or raw-buffer order reversed')
        boundary=bool(frame.discontinuous or (prev is not None and frame.segment!=prev.segment))
        self.stats['sdk_discontinuous']+=frame.discontinuous
        self.stats['segment_changes']+=int(prev is not None and frame.segment!=prev.segment)
        self.stats['unknown_candidate_periods']+=int(frame.period==0)
        if prev is not None and frame.sensor<prev.sensor:
            # Diagnostic only. Native counter interpretation never chooses window boundaries.
            wrap=(prev.sensor-frame.sensor>SENSOR_WRAP_US//2)
            self.stats['sensor_candidate_large_negative_steps' if wrap else 'sensor_candidate_other_negative_steps']+=1
        self.stream_hash.update(HEADER.pack(frame.ready,frame.raw_index,frame.sensor,frame.period,frame.count,frame.discontinuous,frame.segment))
        self.stream_hash.update(frame.data)
        self.stats['decoded_frames']+=1;self.stats['decoded_groups']+=frame.count
        while frame.ready>=self.cur.end:
            if boundary and (prev is None or prev.ready<self.cur.end):
                self.cur.reasons.add('stream_discontinuity')
            self.cur.watermark=frame.ready
            yield self.cur
            self.cur=Window(self.cur.index+1,self.cur.start+STRIDE_NS)
        if boundary and frame.ready>=self.cur.start:
            self.cur.reasons.add('stream_discontinuity')
        if self.cur.start<=frame.ready<self.cur.end:
            t=time.monotonic_ns()
            self.cur.add(frame)
            self.cur.build_ns+=time.monotonic_ns()-t
        else:
            self.stats['stride_gap_frames']+=1
        self.prev=frame


def expand(window):
    """Decoder order and repeated events survive the full-field 3:1 reduction."""
    if not window.frames or not window.count:return np.empty((0,4),dtype=np.int64)
    groups=np.frombuffer(b''.join(fr.data for fr in window.frames),dtype=GROUP)
    if np.any(groups['x']>=960) or np.any(groups['y']>=720) or np.any(groups['y']%8) or np.any(groups['polarity']>1):
        raise ValueError('Malformed NRV event coordinates or polarity')
    times=np.repeat(np.array([(fr.ready-window.start)//1000 for fr in window.frames],dtype=np.int64),
                    [fr.count for fr in window.frames])
    bits=np.unpackbits(groups['mask'][:,None],axis=1,bitorder='little')
    g,i=np.nonzero(bits)
    rows=np.empty((len(g),4),dtype=np.int64)
    rows[:,0]=groups['x'][g]//3
    rows[:,1]=(groups['y'][g]+i)//3
    rows[:,2]=times[g]
    rows[:,3]=(groups['polarity'][g]==0)  # SDK 0=ON; EventCV 1=positive.
    return rows


def represent(window):
    ticks=time.monotonic_ns()
    rows=expand(window)
    after=time.monotonic_ns()
    info={'expansion_ms':(after-ticks)/1e6,'expanded_events':len(rows),
          'events_sha256':hashlib.sha256(rows.astype('<i8',copy=False).tobytes()).hexdigest()}
    if not len(rows):return None,info
    stream=eventcv.from_numpy(rows,order='xytp',sensor_size=(320,240),time_unit='us')
    filtered=stream.hot_pixel_filter(n_std=3.0)
    tensor=filtered.mcts(max_window_ms=50.).numpy()
    if tensor.shape!=(10,240,320) or tensor.dtype!=np.float32 or not np.isfinite(tensor).all():
        raise ValueError('Unexpected EventCV MCTS tensor')
    elapsed=time.monotonic_ns()-after
    info.update(representation_ms=elapsed/1e6, after_hot_pixel_events=len(filtered),
                tensor_sha256=hashlib.sha256(tensor.tobytes()).hexdigest(),
                tensor_nonzero=int(np.count_nonzero(tensor)))
    return (tensor if info['tensor_nonzero'] else None),info

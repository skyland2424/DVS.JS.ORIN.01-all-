"""Direct NRV SDK-group frontend for the pinned EventCV 1.0.3 MCTS contract."""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
from time import monotonic_ns

import numpy as np

HERE=Path(__file__).resolve().parent
F32=C.POINTER(C.c_float)
I32=C.POINTER(C.c_int32)


class FrameRef(C.Structure):
    _fields_=[('data',C.c_void_p),('size',C.c_uint64),('time_us',C.c_int64)]


class Summary(C.Structure):
    _fields_=[(k,C.c_uint64) for k in ('events','survivors','active','hot','active_polarities','retained_polarities','nonzero')]
    _fields_+=[('anchor_us',C.c_int64)]+[(k,C.c_double) for k in ('mean','variance','threshold')]
    _fields_+=[(k,C.c_uint64) for k in ('init_ns','scan_ns','hash_ns','filter_ns','emit_ns','scratch_bytes','row_staging_bytes')]
    _fields_+=[('digest',C.c_ubyte*32)]


@lru_cache(maxsize=1)
def initialize():
    target=HERE/'libdirect_groups.so'
    if not target.is_file():
        raise FileNotFoundError(f'Build the direct-group helper with {HERE/"build_direct_groups.sh"}')
    lib=C.CDLL(str(target))
    lib.direct_groups_abi.argtypes=[];lib.direct_groups_abi.restype=C.c_uint
    lib.direct_groups_summary_size.argtypes=[];lib.direct_groups_summary_size.restype=C.c_size_t
    if lib.direct_groups_abi()!=1 or lib.direct_groups_summary_size()!=C.sizeof(Summary):
        raise RuntimeError('Direct group ABI mismatch; rebuild helper')
    lib.direct_groups_mcts.argtypes=[C.POINTER(FrameRef),C.c_size_t,F32,C.c_size_t,C.POINTER(Summary),
                                     I32,C.c_size_t,C.c_char_p,C.c_size_t]
    lib.direct_groups_mcts.restype=C.c_int
    return lib


_BYTES=C.pythonapi.PyBytes_AsString
_BYTES.argtypes=[C.py_object];_BYTES.restype=C.c_void_p


def _run(window,with_state):
    begin=monotonic_ns()
    lib=initialize()
    n=len(window.frames)
    if n>4096 or not 0<=window.count<=250000:
        raise ValueError('Window resource cap exceeded')
    refs=(FrameRef*n)()
    owners=[]
    total=0
    for i,frame in enumerate(window.frames):
        if type(frame.data) is bytes:
            nbytes=len(frame.data)
            address=_BYTES(frame.data)  # lifetime is pinned by window.frames throughout the native call
        else:
            view=np.frombuffer(frame.data,dtype=np.uint8)
            if view.flags.writeable:
                raise ValueError('Frame payload must be immutable during native group processing')
            nbytes=view.nbytes
            address=view.ctypes.data
            owners.append(view)
        if nbytes!=6*frame.count or not 0<=frame.count<=960*90*2:
            raise ValueError('Frame byte length differs from SDK group count')
        dt=(int(frame.ready)-int(window.start))//1000
        if not 0<=dt<50000:raise ValueError('Frame outside half-open 50 ms window')
        refs[i]=FrameRef(address,nbytes,dt)
        total+=frame.count
    if total!=window.count:raise ValueError('Window group count differs from sum of frame group counts')
    debug=np.empty((4,240,320),dtype='<i4') if with_state else None
    # Match the current frontend's no-evidence path, before allocating a dense tensor.
    if total==0:
        if with_state:debug[0].fill(0);debug[1:3].fill(-1);debug[3].fill(0)
        return None,dict(expansion_ms=0.,representation_ms=(monotonic_ns()-begin)/1e6,expanded_events=0,
                         events_sha256=hashlib.sha256(b'').hexdigest(),input_group_bytes=0,touched_pixels=0,
                         filtered_pixels=0,explicit_event_row_bytes=0,materialized_event_table_bytes=0,
                         streamed_canonical_bytes=0,tensor_bytes=0,native_scratch_bytes=0,
                         frontend='direct_groups',group_count=0,staging_peak_bytes=0),debug
    tensor=np.empty((10,240,320),dtype='<f4')
    summary=Summary();error=C.create_string_buffer(256)
    t_call=monotonic_ns()
    rc=lib.direct_groups_mcts(refs,n,tensor.ctypes.data_as(F32),tensor.size,C.byref(summary),
                              debug.ctypes.data_as(I32) if with_state else None,
                              debug.size if with_state else 0,error,C.sizeof(error))
    t_return=monotonic_ns()
    if rc:raise ValueError(error.value.decode(errors='replace'))
    s=summary
    m=dict(expansion_ms=0.,expanded_events=s.events,group_count=total,events_sha256=bytes(s.digest).hex(),
           frontend='direct_groups',input_group_bytes=total*6,frame_reference_bytes=C.sizeof(refs),
           touched_pixels=s.active,filtered_pixels=s.hot,active_polarity_pixels=s.active_polarities,
           surviving_polarity_pixels=s.retained_polarities,hot_count_mean=s.mean,hot_count_population_variance=s.variance,
           hot_threshold=s.threshold,postfilter_reference_time_us=None if s.anchor_us<0 else s.anchor_us,
           native_scratch_bytes=s.scratch_bytes,staging_peak_bytes=s.row_staging_bytes,
           explicit_event_row_bytes=0,materialized_event_table_bytes=0,streamed_canonical_bytes=s.events*32,
           tensor_bytes=tensor.nbytes,frontend_frame_views_ms=(t_call-begin)/1e6,
           native_call_ms=(t_return-t_call)/1e6,native_initialize_ms=s.init_ns/1e6,
           group_accumulate_including_event_hash_ms=s.scan_ns/1e6,event_hash_update_ms=s.hash_ns/1e6,
           hot_filter_ms=s.filter_ns/1e6,emit_tensor_ms=s.emit_ns/1e6)
    if s.events:
        t_hash=monotonic_ns()
        m.update(tensor_nonzero=s.nonzero,after_hot_pixel_events=s.survivors,
                 tensor_sha256=hashlib.sha256(memoryview(tensor)).hexdigest())
        m['tensor_hash_ms']=(monotonic_ns()-t_hash)/1e6
    m['representation_ms']=(monotonic_ns()-begin)/1e6
    return tensor if s.nonzero else None,m,debug


def represent_groups(window):
    tensor,meta,_=_run(window,False)
    return tensor,meta


def inspect_groups(window):
    """Validation only: add 4 int32 planes: counts, latest OFF us, latest ON us, hot mask."""
    return _run(window,True)

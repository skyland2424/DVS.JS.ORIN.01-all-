"""Small regression fixtures for the installed NRV decoder-to-EventCV contract."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from contract import Frame, GROUP, HEADER, SENSOR_WRAP_US, Window, WindowBuilder, expand, records, represent


def frame(order, ready, rows=(), sensor=700, gap=0, segment=0):
    buf=np.array(list(rows),dtype=GROUP).tobytes()
    return Frame(order,ready,order,sensor,0,gap,segment,buf,len(rows))


class AdapterTests(unittest.TestCase):
    def test_spatial_full_field_and_polarity_channels(self):
        w=Window(0,1_000_000)
        w.add(frame(0,w.start,[(959,712,128,0),(0,0,1,1)]))
        np.testing.assert_array_equal(expand(w), [[319,239,0,1],[0,0,0,0]])
        x,stats=represent(w)
        self.assertEqual(stats['expanded_events'],2)
        self.assertTrue(np.all(x[:5,0,0]>0) and np.all(x[5:,0,0]==0))
        self.assertTrue(np.all(x[5:,239,319]>0) and np.all(x[:5,239,319]==0))

    def test_mcts_age_channels_and_clock_shift(self):
        # The newest retained event at +0.5 ms anchors all relative recencies.
        # Moving both host timestamps within the 50 ms window preserves the tensor.
        results=[]
        for shift in (0,40_000_000):
            w=Window(0,1_000_000_000)
            w.add(frame(0,w.start+shift,[(0,0,1,0),(3,0,1,1)]))
            w.add(frame(1,w.start+shift+500_000,[(6,0,1,0),(9,0,1,1)]))
            x,_=represent(w)
            expected=np.maximum(0.,1.-.5/np.geomspace(1.,50.,5))
            np.testing.assert_allclose(x[5:,0,0],expected,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(x[:5,0,1],expected,rtol=1e-5,atol=1e-6)
            np.testing.assert_array_equal(x[5:,0,2],np.ones(5))
            np.testing.assert_array_equal(x[:5,0,3],np.ones(5))
            results.append(x)
        np.testing.assert_array_equal(*results)

    def test_no_deduplication_or_invented_times(self):
        w=Window(0,10_000)
        w.add(frame(0,w.start,[(0,0,3,0),(1,0,1,1)]))
        w.add(frame(1,w.start+5_000,[(0,0,1,0)]))
        rows=expand(w)
        np.testing.assert_array_equal(rows,[[0,0,0,1],[0,0,0,1],[0,0,0,0],[0,0,5,1]])

    def test_half_open_edges_stride_wrap_and_discontinuity(self):
        b=WindowBuilder(); closed=[]; origin=1_000_000
        for i,(dt,native,gap,seg) in enumerate([(0,SENSOR_WRAP_US-1,0,0),(49_999_999,0,0,0),
                                               (50_000_000,1,0,0),(100_000_000,2,1,1),(150_000_000,3,0,1)]):
            closed.extend(b.feed(frame(i,origin+dt,[(0,0,1,0)],native,gap,seg)))
        self.assertEqual([w.nframes for w in closed],[2,1])
        self.assertEqual([w.reasons for w in closed],[set(),{'stream_discontinuity'}])
        self.assertEqual(b.stats['sensor_candidate_large_negative_steps'],1)
        self.assertEqual(b.stats['stride_gap_frames'],2)

    def test_missing_edges_never_bridge_gap(self):
        b=WindowBuilder(); list(b.feed(frame(0,1_000_000)))
        closed=list(b.feed(frame(1,271_000_000,gap=1,segment=1)))
        self.assertEqual([w.index for w in closed],[0,1,2])
        self.assertTrue(all('stream_discontinuity' in w.reasons for w in closed))

    def test_empty_window_and_malformed_group(self):
        w=Window(0,0);self.assertIsNone(represent(w)[0])
        for bad in ((960,0,1,0),(1,719,1,0),(1,8,1,2)):
            invalid=Window(0,0);invalid.add(frame(0,0,[bad]))
            with self.assertRaises(ValueError): expand(invalid)

    def test_truncated_records(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'frames.bin';p.write_bytes(HEADER.pack(100,0,0,0,1,0,0)+b'!')
            with self.assertRaises(ValueError):list(records(p))


if __name__=='__main__':unittest.main(verbosity=2)

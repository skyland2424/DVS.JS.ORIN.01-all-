"""Regression checks for ID alignment, score direction, geography, and denominators."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluate_route import evaluate


class RouteEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.npz = Path(self.tmp.name) / 'desc.npz'
        def win(ident, lat, start, traversal):
            return dict(id=ident, lat=lat, lon=0, start_us=start, end_us=start+50000, traversal=traversal)
        # 0.0009 degrees -> ~100 m. Gallery order and archive order deliberately disagree.
        self.selection = {'positive_radius_m': 70, 'windows': [
            win('z', .0009, 0, 'ref'), win('a', 0, 100000, 'ref'), win('b', 0, 200000, 'ref'),
            win('q-hit', 0, 0, 'qry'), win('q-near-miss', 0, 60000000, 'qry'),
            win('q-missing', 0, 120000000, 'qry'), win('q-uncovered', .1, 130000000, 'qry')]}
        self.ids = ['b','q-near-miss','z','q-hit','q-uncovered','a']
        self.rows = np.zeros((6,2048), np.float32)
        self.rows[[0,3,4,5],0] = 1
        self.rows[[1,2],1] = 1
        self.save()

    def save(self, **extra):
        info = dict(ids=self.ids, vectors=self.rows, descriptor_stage='post_residual_head_l2',
                    metric='inner_product_descending', selection_sha256='fixed')
        info.update(extra)
        np.savez(self.npz, **info)

    def run_eval(self):
        return evaluate(self.selection,self.npz,'ref','qry',60,0,'fixed')

    def test_alignment_and_denominators(self):
        r = self.run_eval()
        self.assertEqual(r['recall_at_k']['1']['count'],1)
        self.assertEqual(r['recall_at_k']['5']['count'],2)
        self.assertEqual(r['recall_at_k']['1']['denominator'],3)
        self.assertEqual(r['queries']['invalid_descriptor_counts'],{'missing':1})
        self.assertEqual(r['queries']['excluded_no_geographic_positive'],1)
        self.assertEqual(r['hits_over_all_attempted']['1']['denominator'],4)
        per_query = {q['id']:q for q in r['per_query']}
        self.assertEqual([c['id'] for c in per_query['q-hit']['ranked']],['a','b','z'])
        self.assertEqual(per_query['q-near-miss']['ranked'][0]['id'],'z')
        self.assertEqual(per_query['q-near-miss']['positive_ranks'],[2,3])
        self.assertEqual(r['near_negative_diagnostics']['gps_evaluable_top1_misses_in_band_over_misses'],
                         {'count':1,'denominator':2,'fraction':.5})
        self.assertEqual(len(r['time_blocks']['by_nonempty_block']),3)

    def test_no_usable_positive_keeps_query_in_denominator(self):
        self.rows[[0,5]] = 0
        self.save()
        r = self.run_eval()
        self.assertEqual(r['queries']['gps_evaluable_without_usable_positive'],3)
        self.assertEqual(r['gallery']['invalid_descriptors'],{'a':'zero','b':'zero'})
        self.assertEqual(r['recall_at_k']['10']['count'],0)

    def test_wrong_artifact(self):
        for extra in ({'metric':'distance'}, {'selection_sha256':'other'},
                      {'descriptor_stage':'pooled'}, {'ids':self.ids[:-1]+['b']}):
            with self.subTest(extra=extra):
                self.save(**extra)
                with self.assertRaises(ValueError):
                    self.run_eval()

    def test_geographic_label_mismatch(self):
        self.selection['windows'][3]['positive_ids'] = ['z']
        with self.assertRaisesRegex(ValueError,'positive_ids'):
            self.run_eval()


if __name__ == '__main__':
    unittest.main()

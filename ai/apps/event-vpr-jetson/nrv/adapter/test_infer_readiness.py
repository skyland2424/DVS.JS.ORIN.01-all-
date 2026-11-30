"""Exercise actual producer/consumer lifecycle using a CPU-only model stand-in."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import nrv_infer as ni
from contract import Frame


class TinyEncoder:
    def __init__(self, device, attention_backend='eager'):
        self.tid=None
    def warmup(self):
        self.tid=threading.get_native_id()
        return {'all_six_sites_warmed':True,'warmup_thread_id':self.tid,
                'warmup_finished_monotonic_ns':time.monotonic_ns()}
    def encode(self,x):
        if self.tid!=threading.get_native_id(): raise ValueError('Wrong execution thread')
        desc=np.zeros(2048,dtype=np.float32);desc[0]=1
        return desc,{}
    def close(self):pass


class Readiness(unittest.TestCase):
    def exercise(self,mode,broken=False):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            folder=Path(tmp); src=folder/'tap.bin';src.touch();out=folder/'out'
            argv=['nrv_infer','--mode',mode,'--input',str(src),'--out',str(out),'--device','cpu']
            def feed(*args):
                ready=json.loads((out/'ready.json').read_text())
                assert ready['ready_monotonic_ns']>=ready['initialization']['warmup_finished_monotonic_ns']
                start=time.monotonic_ns()-60_000_000
                for i in range(7):
                    yield Frame(i,start+10_000_000*i,i,i*10_000,10_000,0,0,b'',0)
            with patch('sys.argv',argv),patch.object(ni,'Encoder',TinyEncoder),patch.object(ni,'records',feed),patch.object(ni,'represent',return_value=(np.zeros(1),{})):
                if broken:
                    with patch.object(TinyEncoder,'warmup',side_effect=RuntimeError('warmup failure')):
                        with self.assertRaisesRegex(RuntimeError,'warmup failure'):ni.main()
                    self.assertFalse((out/'ready.json').exists())
                    return
                ni.main()
            run=json.loads((out/'run.json').read_text())
            self.assertEqual(run['completion_counts'].get('descriptor'),1)
            self.assertEqual(run['inference_thread_ids'],[run['initialization']['warmup_thread_id']])
            self.assertEqual(run['initialization']['warmup_thread_id']==threading.get_native_id(),mode=='replay')
            self.assertEqual(run['queue_metrics']['peak_pending_jobs'],int(mode=='live'))

    def test_worker_thread_warmth(self):self.exercise('live')
    def test_sequential_thread_warmth(self):self.exercise('replay')
    def test_failed_worker_never_becomes_ready(self):self.exercise('live',broken=True)


if __name__=='__main__':unittest.main()

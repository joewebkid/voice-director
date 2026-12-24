import sys,unittest,tempfile,io
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from director import dump,sha,read
from pool import Pool,order
class TestPool(unittest.TestCase):
    def setUp(self):
        ram=patch('psutil.virtual_memory',return_value=SimpleNamespace(available=8*2**30))
        ram.start()
        self.addCleanup(ram.stop)
    def test_order(self):
        cues=[dict(speaker='a',spoken='long'),dict(speaker='a',spoken='x')]
        self.assertEqual(order(cues,['b','a']),[(cues[i],n) for n in ('b','a') for i in (1,0)])
    def test_reuse_restart(self):
        with tempfile.TemporaryDirectory() as tmp,Pool(dict(optimized=dict(idle=2),timeout_seconds=10)) as pool:
            folder=Path(tmp)
            j=dict(model=dict(engine='s2',binary=sys.executable,weights='w'),ref=dict(),hashes={},policy={},optimized={})
            import pool as module
            old=module.__file__
            module.__file__=str(folder/'pool.py')
            try:
                (folder/'worker.py').write_text("""import json,sys,pathlib,os
for line in sys.stdin:
 folder,status=json.loads(line)
 pathlib.Path(status).write_text(json.dumps(dict(pid=os.getpid())))
""")
                def call():
                    pool.run('synth',sys.executable,folder,j,io.StringIO())
                    return read(folder/'synth-timing.json')['pid']
                first=call()
                self.assertEqual(first,call())
                pool.workers['synth'][1].kill()
                pool.workers['synth'][1].wait()
                second=call()
                self.assertNotEqual(first,second)
                j['hashes']['x']='new'
                self.assertNotEqual(second,call())
            finally:module.__file__=old
    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp,Pool(dict(optimized=dict(idle=3),timeout_seconds=10)) as pool:
            d=Path(tmp)
            f=d/'weights'
            f.write_bytes(b'old')
            j=dict(model={},hashes={str(f):sha(f)})
            dump(d/'job.json',j)
            f.write_bytes(b'new')
            with self.assertRaisesRegex(RuntimeError,'Changed input'):
                pool.run('synth',sys.executable,d,j,io.StringIO())
            self.assertFalse(pool.workers)

    def test_low_memory(self):
        with Pool(dict(optimized=dict(idle=2))) as pool:
            with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=0)):
                with self.assertRaisesRegex(RuntimeError,'Low RAM'):
                    pool.run('synth',sys.executable,Path('.'),dict(model={},hashes={}),io.StringIO())
                self.assertFalse(pool.workers)

    def test_busy_engine(self):
        with Pool(dict(optimized=dict(gpu_lock='unused'))) as pool:
            with patch('psutil.process_iter',return_value=[SimpleNamespace(info=dict(name='strata-engine.exe'))]):
                with self.assertRaisesRegex(BlockingIOError,'External engine'):
                    with pool.lease():self.fail('acquired busy device')

    def test_espeech_staging(self):
        from worker import load_espeech
        from unittest.mock import Mock
        loader=Mock()
        model=dict(device='cuda',weights='model.pt',vocab='vocab')
        network=load_espeech(loader,'DiT',{},model,True)
        loader.assert_called_once_with('DiT',{},'model.pt',vocab_file='vocab',device='cpu')
        network.to.assert_called_once_with('cuda')
        network.half.assert_not_called()
        loader.reset_mock()
        load_espeech(loader,'DiT',{},model,False)
        self.assertEqual(loader.call_args.kwargs['device'],'cuda')
        network.to.assert_not_called()

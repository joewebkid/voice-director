import copy,sys,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from director import dump,key,sha
from runtime_config import configure,accelerated,stage_inputs,stage_hashes,identity,prior_takes,reuse_prior
from worker import stress_index

class RuntimeTest(unittest.TestCase):
    def test_profile(self):
        with tempfile.TemporaryDirectory() as t,patch.dict(os.environ,{'VOICE_DIRECTOR_LEGACY':'0'}):
            home=Path(t)
            cfg=dict(lock='lock',models={'rl':dict(engine='espeech',weights='x',revision='a',device='cpu',steps=28)})
            dump(home/'runtime.json',dict(enabled=True,lock='lock',models=cfg['models'],options=dict(idle=900)))
            self.assertIsNone(configure(dict(cfg,lock='another'),['rl'],home))
            self.assertIsNone(configure(dict(cfg,optimized=False),['rl'],home))
            custom=copy.deepcopy(cfg)
            custom['models']['rl']['weights']='different'
            self.assertIsNone(configure(custom,['rl'],home))
            rt=configure(cfg,['rl'],home)
            resolved=accelerated(cfg['models']['rl'],rt['models']['rl'])
            self.assertEqual((resolved['device'],resolved['steps']),('cuda',28))
            self.assertEqual(cfg['models']['rl']['device'],'cpu')

    def test_stage_scope(self):
        with tempfile.TemporaryDirectory() as t:
            checkpoint=Path(t)/'ecapa'
            checkpoint.write_bytes(b'one')
            j=dict(hashes={'tts':'weight'},model={'engine':'f5'},policy={'speaker':str(checkpoint)},ref={'audio':'a'})
            stage_inputs(j)
            self.assertNotIn('tts',stage_hashes('qa',j))
            self.assertNotIn(str(checkpoint),stage_hashes('synth',j))
            old=identity('qa',j)
            self.assertEqual(old,identity('qa',dict(j,ref={'audio':'b'},model={'engine':'s2'})))
            checkpoint.write_bytes(b'two')
            other=dict(j,hashes={'tts':'weight'})
            stage_inputs(other)
            self.assertNotEqual(old,identity('qa',other))

    def test_stress(self):
        empty=lambda word:None
        self.assertEqual(stress_index('ведёрко',empty),1)
        self.assertEqual(stress_index('Ёлка',empty),0)
        self.assertEqual(stress_index('ведёрко',lambda w:2),2)
        self.assertIsNone(stress_index('слово',empty))
        self.assertIsNone(stress_index('ёлка-ёлка',empty))

    def test_preserve(self):
        with tempfile.TemporaryDirectory() as t:
            prev=Path.cwd()
            try:
                os.chdir(t)
                j=dict(worker='old',director='old',hashes={'input':'valid'},cue={'revision':1})
                folder=Path('takes')/key(j)
                folder.mkdir(parents=True)
                dump(folder/'job.json',j)
                dump(folder/'result.json',dict(take=key(j),outputs={'job.json':sha(folder/'job.json')}))
                index=prior_takes()
                self.assertTrue(reuse_prior(index,dict(j,worker='new')))
                self.assertFalse(reuse_prior(index,dict(j,cue={'revision':2})))
                (folder/'job.json').write_bytes(b'changed')
                with self.assertRaises(ValueError):reuse_prior(index,j)
            finally:os.chdir(prev)

    def test_hybrid_layers(self):
        with tempfile.TemporaryDirectory() as t:
            binary=Path(t)/'s2.exe'
            binary.write_bytes(b'fake')
            spec=dict(binary=str(binary),files={'s2.exe':sha(binary)},layers=8)
            m=accelerated(dict(engine='s2',seed=5426),spec)
            self.assertEqual((m['layers'],m['backend'],m['seed']),(8,'cuda',5426))
            binary.write_bytes(b'changed')
            with self.assertRaises(ValueError):accelerated(dict(engine='s2'),spec)

    def test_asr_fallback(self):
        import worker
        from types import SimpleNamespace
        from unittest.mock import Mock
        asr=Mock()
        asr.transcribe.return_value=([SimpleNamespace(text='ok')],None)
        with patch.object(worker,'cache',{}),patch.object(worker,'timing',{}),patch.dict(sys.modules,{'faster_whisper':SimpleNamespace(WhisperModel=Mock(return_value=asr))}),patch.object(worker.subprocess,'run',return_value=SimpleNamespace(returncode=1)):
            self.assertEqual(worker.recognize(Path('.'),dict(optimized=dict(whisper_cuda=True),policy=dict(asr='local'))),'ok')
            self.assertEqual(worker.timing['asr_device'],'cpu')

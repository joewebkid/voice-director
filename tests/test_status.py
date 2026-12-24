import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from director import dump
from status import describe


class ConfigurationTest(unittest.TestCase):
    def test_explicit_and_machine_settings(self):
        cfg=dict(lock='shared',selected_models=['rl'],models={'rl':dict(engine='espeech',weights='w',revision='r',steps=28,device='cpu')})
        with TemporaryDirectory() as tmp, patch.dict('os.environ',{'VOICE_DIRECTOR_LEGACY':'0'}):
            home=Path(tmp)
            dump(home/'runtime.json',dict(enabled=True,lock='shared',models=cfg['models'],options=dict(whisper_cuda=True)))
            info=describe(cfg,home=home)
            self.assertEqual(info['models']['rl']['device'],'cuda')
            self.assertEqual(info['models']['rl']['steps'],28)
            self.assertEqual(info['whisper_requested'],'cuda/int8_float32')
            self.assertNotIn('optimized',cfg)
            self.assertEqual(describe(dict(cfg,optimized=False),home=home)['models']['rl']['device'],'cpu')

    def test_fish_and_stop(self):
        with TemporaryDirectory() as tmp:
            stop=Path(tmp)/'PAUSE'
            stop.touch()
            cfg=dict(optimized=dict(stop_files=[str(stop)]),selected_models=['fish'],models={'fish':dict(engine='s2',layers=8,pipe=True)})
            info=describe(cfg)
            self.assertTrue(info['stop_file_present'])
            self.assertEqual(info['models']['fish']['gpu_layers'],8)
            with self.assertRaises(ValueError):describe(cfg,['other'])

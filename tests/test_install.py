import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import install
import director

class Installation(unittest.TestCase):
    def test_interactive(self):
        self.assertEqual(install.choose(None,lambda _: '2'),['rl'])
        self.assertEqual(install.choose(None,lambda _: '1, 4'),['baseline','fish'])
        self.assertEqual(install.choose(list(install.MODELS)),list(install.MODELS))
        for value in ([],['0'],['unknown'],['rl','2']):
            with self.assertRaises(SystemExit):install.choose(value)

    def test_no_download_without_selection(self):
        with patch.object(sys,'argv',['install.py']),patch('sys.stdin.isatty',return_value=False),patch.object(install,'prepare') as prepare:
            with self.assertRaises(SystemExit):install.main()
            prepare.assert_not_called()

    def test_silero_does_not_build_fish_or_install_f5(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch.object(install,'environment',return_value='python') as env,patch.object(install,'shared',return_value=temp),patch.object(install,'build_s2') as build,patch.object(install,'command'),patch.object(install.shutil,'which',return_value='ffmpeg'),patch.object(install,'weights',return_value={'engine':'silero'}) as weights:
                cfg=install.prepare(root,['v5_ru'])
                self.assertEqual([call.args[1] for call in env.call_args_list],['qa','accent'])
                build.assert_not_called()
                weights.assert_called_once_with(root,'v5_ru')
                self.assertEqual(cfg['selected_models'],['v5_ru'])

    def test_install_to_private_home_and_project(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            home=root/'private'
            project=root/'work'
            cfg={'selected_models':['rl'],'models':{'rl':{'engine':'espeech'}},'qa':{}}
            with patch.dict(os.environ,{'CODEX_HOME':str(root/'codex')}),patch.object(sys,'argv',['install.py','--home',str(home),'--project',str(project),'--models','rl']),patch.object(install,'prepare',return_value=cfg),patch.object(install,'check'):
                install.main()
                self.assertTrue((root/'codex/skills/voice-director/SKILL.md').is_file())
                self.assertEqual(director.read(project/'local.json'),cfg)
                self.assertFalse((root/'codex/skills/voice-director/profile.json').exists())

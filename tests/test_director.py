import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import director as d

class TestDirector(unittest.TestCase):
    def test_normalization(self):
        for caption,spoken in [('в 2026 году','в две тысячи двадцать шестом году'),
                               ('в 2023 году','в две тысячи двадцать третьем году'),
                               ('20 000 кредитов','двадцать тысяч кредитов')]:
            self.assertEqual(d.normalized(dict(caption=caption)),spoken)
        with self.assertRaises(ValueError):d.normalized(dict(caption='рейс 503'))

    def test_context_and_leak(self):
        class Accent:
            def process_all(self,text):
                assert text=='Он здесь. Он стоит. Это маяк.'
                return 'Он здесь. Он сто+ит. +Это ма+як.'
        self.assertEqual(d.prepare(dict(caption='Он стоит.',before='Он здесь.',after='Это маяк.'),Accent())['marked'],'Он сто+ит.')
        self.assertEqual(d.leak('Last two. Да.','My last two!','Да.'),2)
        self.assertEqual(d.leak('Что дальше?','И что дальше?','Что дальше?'),0)
        with self.assertRaises(ValueError):d.prepare(dict(caption='Стоит.',marked='Ст+о+ит.'))

    def test_selection_history(self):
        import os
        previous=Path.cwd()
        self.addCleanup(os.chdir,previous)
        with tempfile.TemporaryDirectory() as temp:
            def cli(*args):
                with patch.object(sys,'argv',['director',args[0],temp,*args[1:]]):
                    try:d.main()
                    finally:os.chdir(previous)
            root=Path(temp)
            with patch.dict(os.environ,{'VOICE_DIRECTOR_HOME':temp}):
                cli('init')
            cli('plan')
            scene=d.read(root/'scene.json')
            cfg=d.read(root/'local.json')
            # Fixture only. No synthesis, approvals or access to a production project.
            for c in d.read(root/'plan.json')['cues']:
                for name,issues in [('good',[]),('bad',['voice'])]:
                    job=dict(hashes={},name=name,cue=c)
                    ident=d.key(job)
                    folder=root/'takes'/ident
                    folder.mkdir(parents=True)
                    d.dump(folder/'job.json',job)
                    (folder/'final.mp3').write_bytes(b'fixture')
                    d.dump(folder/'qa.json',dict(issues=issues))
                    row=dict(event='evaluated',take=ident,scene=d.key([c,scene['voices']['pilot'],cfg['qa']]),
                        model=name,speaker='pilot',channel=c['channel'],cue=c['id'],
                        outputs={p.name:d.sha(p) for p in folder.iterdir()},
                        qa=dict(issues=issues,warnings=[],score=.99 if issues else .7,seconds=1.2))
                    with (root/'events.jsonl').open('a') as f:print(json.dumps(row),file=f)
            cli('report')
            report=d.read(root/'report.json')
            first=report['cues'][0]
            self.assertEqual(first['suggested'],first['ranked'][1]['take'])
            with self.assertRaises(ValueError):cli('pick','--take',first['ranked'][0]['take'],'--by','test','--note','bad')
            cli('pick','--take',first['suggested'],'--by','test','--note','reviewed')
            self.assertEqual(len(d.read(root/'delivery.json')),1)
            scene['cues'][0]['revision']+=1
            d.dump(root/'scene.json',scene)
            cli('plan')
            cli('report')
            self.assertFalse(d.read(root/'delivery.json'))
            self.assertTrue(d.read(root/'report.json')['cues'][1]['suggested'])

"""Machine-local acceleration for matching Voice Director installations."""
import os
from pathlib import Path
from director import read,sha,key

def configure(cfg,names,home=None):
    if 'optimized' in cfg or os.environ.get('VOICE_DIRECTOR_LEGACY')=='1':return None
    home=Path(home or os.environ.get('VOICE_DIRECTOR_HOME',Path.home()/'.voice-director'))
    path=home/'runtime.json'
    if not path.is_file():return None
    rt=read(path)
    if not rt.get('enabled') or not rt.get('lock') or cfg.get('lock')!=rt['lock']:return None
    for name in names:
        spec=rt.get('models',{}).get(name)
        m=cfg['models'][name]
        if not spec or m.get('engine') not in ('f5','espeech','s2') or any(m.get(k)!=spec.get(k) for k in ('engine','weights','revision')):return None
    cfg['optimized']=rt['options']
    return rt

def accelerated(model,spec):
    if model['engine']=='s2':
        exe=Path(spec['binary'])
        for name,digest in spec['files'].items():
            if sha(exe.parent/name)!=digest:raise ValueError('Fish runtime changed: '+name)
        layers=int(spec.get('layers',0))
        if layers<0:raise ValueError('Specify a bounded GPU layer count')
        return dict(model,binary=str(exe),pipe=True,seed=model.get('seed',42),layers=layers,backend='cuda')
    return dict(model,device='cuda',precision='fp32')

def prior_takes():
    index={}
    for result in Path('takes').glob('*/result.json'):
        job=result.with_name('job.json')
        if not job.is_file():continue
        j=read(job)
        if 'optimized' in j or key(j)!=result.parent.name:continue
        index[key({k:v for k,v in j.items() if k not in ('worker','director')})]=result
    return index

def reuse_prior(index,job):
    result=index.get(key({k:v for k,v in job.items() if k not in ('worker','director')}))
    if not result:return False
    old=read(result)
    if old.get('take')!=result.parent.name or not old.get('outputs') or not all(
            sha(result.parent/f)==v for f,v in old['outputs'].items()):
        raise ValueError('Modified take: preserve evidence and change revision')
    return True

def identity(phase,job):
    if phase=='qa':
        return ('qa',job['policy'],job.get('qa_hashes',job['hashes']))
    return ('synth',job['model'],job.get('synth_hashes',job['hashes']),job.get('ref'),job.get('optimized'))

def stage_hashes(phase,job):
    return job.get(phase+'_hashes',job['hashes'])

def stage_inputs(job,ffmpeg=None):
    synth=job['hashes'].copy()
    qa={}
    def add(files,path):
        if not path:return
        p=Path(path)
        if p.is_file():files[str(p)]=sha(p)
        elif p.is_dir():
            for f in p.rglob('*'):
                if f.is_file() and f.suffix not in ('.pyc','.log','.tmp'):files[str(f)]=sha(f)
    add(synth,job['model'].get('vocoder'))
    for field in ('asr','speaker','meter2'):add(qa,job['policy'].get(field))
    if ffmpeg and Path(ffmpeg).is_file():
        synth[ffmpeg]=qa[ffmpeg]=sha(ffmpeg)
    job.update(synth_hashes=synth,qa_hashes=qa,hashes={**synth,**qa})

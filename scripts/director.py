"""Local serial dubbing. No input text is executed as a command."""
import argparse, datetime, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
def read(p):
    return json.loads(Path(p).read_text('utf-8-sig'))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(p, data):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')
    tmp.replace(p)

def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def words(t):
    return re.findall(r'[а-яa-z0-9]+', t.casefold().replace('ё','е'))

def clean(t):
    return re.sub(r'\s+', ' ', t).strip()

def checked(t):
    if re.search(r'\d|\+(?![аеёиоуыэюя])|\[|\]',t,re.I):
        raise ValueError('Unresolved number, tag or stress marker: '+t)
    for w in re.findall('[а-яё+]+',t,re.I):
        if w.count('+')>1:
            raise ValueError('Multiple stress marks: '+w)
    return t

def normalized(c):
    text=clean(c.get('spoken', c['caption']))
    if re.search(r'\d', text):
        from num2words import num2words
        def year(m):
            n=int(m[2])
            if not 2001<=n<=2099:
                return m[0]
            ordinal=num2words(n,lang='ru',to='ordinal')
            if ordinal.endswith('третий'):return m[1]+ordinal[:-2]+'ьем году'
            if not ordinal.endswith(('ый','ой')): return m[0]
            return m[1]+ordinal[:-2]+'ом году'
        text=re.sub(r'(\bв )(\d{4}) году\b',year,text,flags=re.I)
        def amount(m):
            n=int(m[1].replace(' ',''))
            ending='кредитов' if 11<=n%100<=14 else {1:'кредит',2:'кредита',3:'кредита',4:'кредита'}.get(n%10,'кредитов')
            if ending!=m[2]: return m[0]
            return num2words(n,lang='ru')+' '+ending
        text=re.sub(r'(?<![\w.,-])(\d{1,3}(?: \d{3})+|\d+) (кредит(?:а|ов)?)\b',amount,text)
    return checked(text)

def prepare(c,accent=None):
    text=normalized(c)
    if 'marked' in c:
        marked=c['marked']
    elif accent:
        context=[clean(x) for x in (c.get('before',''),text,c.get('after',''))]
        output=accent.process_all(' '.join(context))
        tokens=lambda s:re.findall(r'[+а-яёa-z0-9]+',s,re.I)
        if words(output.replace('+',''))!=words(' '.join(context)):
            raise ValueError('Context token drift; supply marked explicitly')
        i=len(tokens(context[0]))
        it=iter(tokens(output)[i:i+len(tokens(text))])
        marked=re.sub(r'[а-яёa-z0-9]+',lambda _:next(it),text,flags=re.I)
    else:
        raise ValueError('Supply marked or enable RUAccent')
    if clean(marked.replace('+','')).lower().replace('ё','е')!=text.lower().replace('ё','е'):
        raise ValueError('Pronunciation changed the dialogue')
    return dict(c,spoken=text,marked=checked(marked))

def leak(transcript,reference,spoken):
    a,r,s=map(words,(transcript,reference,spoken))
    return max([i for i in range(2,min(len(a),len(r))+1) if r[-i:]==a[:i]!=s[:i]] or [0])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['init','plan','run','report','pick','feedback'])
    parser.add_argument('project',type=Path)
    parser.add_argument('--models',nargs='+',help='Any nonempty subset of installed IDs')
    parser.add_argument('--accent',action='store_true')
    parser.add_argument('--take')
    parser.add_argument('--by')
    parser.add_argument('--note')
    args=parser.parse_args()
    root=args.project.resolve()
    if args.action=='init':
        root.mkdir(parents=True,exist_ok=True)
        profile=Path(os.environ.get('VOICE_DIRECTOR_HOME',Path.home()/'.voice-director'))/'profile.json'
        if not (root/'scene.json').exists():shutil.copyfile(HERE.parent/'examples/scene.json',root/'scene.json')
        if not (root/'local.json').exists():
            shutil.copyfile(profile if profile.exists() else HERE.parent/'examples/local.json',root/'local.json')
        return
    os.chdir(root)
    cfg=read('local.json')
    if cfg.get('ffmpeg'):
        os.environ['FFMPEG']=cfg['ffmpeg']
        os.environ['PATH']=str(Path(cfg['ffmpeg']).parent)+os.pathsep+os.environ['PATH']
    sys.path.extend(cfg.get('extra_paths',[]))
    scene=read('scene.json')
    cues=scene['cues']
    if len(set(c['id'] for c in cues))!=len(cues):raise ValueError('Duplicate cue')
    for c in cues:
        if c['channel'] not in ['station','radio']:raise ValueError('Unknown channel')
    history=Path('events.jsonl')
    def event(kind,**data):
        with history.open('a',encoding='utf-8') as f:
            print(json.dumps(dict(event=kind,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**data),ensure_ascii=False,allow_nan=False),file=f)
            f.flush()
            os.fsync(f.fileno())
    if args.action=='plan':
        if cfg.get('accent_python') and Path(sys.executable).absolute()!=Path(cfg['accent_python']).absolute():
            command=[cfg['accent_python'],'-X','utf8',str(HERE/'director.py'),'plan',str(root)]
            return subprocess.run(command+(['--accent'] if args.accent else []),check=True)
        accent=None
        if args.accent:
            import onnxruntime as ort
            create_session=ort.InferenceSession
            def bounded_session(*args,**kwargs):
                if len(args)<2 and 'sess_options' not in kwargs:
                    opts=ort.SessionOptions()
                    opts.intra_op_num_threads=opts.inter_op_num_threads=1
                    kwargs['sess_options']=opts
                return create_session(*args,**kwargs)
            ort.InferenceSession=bounded_session
            from ruaccent import RUAccent
            accent=RUAccent()
            accent.load(omograph_model_size='turbo3.1',use_dictionary=True,tiny_mode=False,device='CPU',**cfg.get('accent_options',{}))
        plan=[prepare(c,accent) for c in cues]
        dump(Path('plan.json'),dict(source=key(scene),cues=plan))
        print(json.dumps(plan,ensure_ascii=False,indent=2))
        return
    plan=read('plan.json')
    if plan['source']!=key(scene):raise ValueError('Scene changed: plan again')
    versions={c['id']:key([c,scene['voices'][c['speaker']],cfg['qa']]) for c in plan['cues']}
    if args.action=='run':
        names=args.models or cfg.get('selected_models',[])
        if not names or len(set(names))!=len(names) or set(names)-set(cfg['models']):
            parser.error('Choose one or more distinct installed IDs: '+', '.join(cfg['models']))
        if cfg.get('qa_python') and Path(sys.executable).absolute()!=Path(cfg['qa_python']).absolute():
            return subprocess.run([cfg['qa_python'],'-X','utf8',str(HERE/'director.py'),'run',str(root),'--models',*names],check=True)
        import filelock
        from contextlib import nullcontext
        from pool import Pool,order
        from runtime_config import configure,accelerated,prior_takes,reuse_prior,stage_inputs
        runtime=configure(cfg,names)
        enabled=bool(cfg.get('optimized'))
        if runtime:
            for name in names:
                fish='Fish CPU + CUDA' if runtime['models'][name].get('layers') else 'Fish CPU pipe'
                print(name,fish if cfg['models'][name]['engine']=='s2' else 'CUDA FP32',flush=True)
        jobs=order(plan['cues'],names) if enabled else [(c,n) for c in plan['cues'] for n in names]
        with filelock.FileLock(cfg.get('lock','voice.lock'),timeout=0), (Pool(cfg) if enabled else nullcontext()) as pool:
            legacy=prior_takes() if runtime else {}
            for c,name in jobs:
                if pool and any(Path(f).exists() for f in pool.options.get('stop_files',[])):
                    raise RuntimeError('Queue paused')

                ref=scene['voices'][c['speaker']]
                model=cfg['models'][name]
                paths=[model['weights'],*([model['vocab']] if 'vocab' in model else [])]
                if model['engine']!='silero':paths.append(ref['audio'])
                if model['engine']=='s2':paths.append(model['binary'])
                if model.get('tokenizer'):paths.append(model['tokenizer'])
                job=dict(cue=c,ref=ref,model=model,name=name,hashes={p:sha(p) for p in paths},
                         policy=cfg['qa'],worker=sha(HERE/'worker.py'),director=sha(__file__),operator=cfg['operator'])
                if runtime:
                    if reuse_prior(legacy,job):continue
                    model=job['model']=accelerated(model,runtime['models'][name])
                    if model['engine']=='s2':
                        job['hashes'].pop(cfg['models'][name]['binary'],None)
                        job['hashes'][model['binary']]=sha(model['binary'])
                if pool:
                    job.update(optimized=cfg['optimized'],pool=sha(HERE/'pool.py'),runtime=sha(HERE/'runtime_config.py'))
                    stage_inputs(job,cfg.get('ffmpeg'))
                ident=key(job)
                folder=Path('takes')/ident
                folder.mkdir(parents=True,exist_ok=True)
                result=folder/'result.json'
                if result.exists():
                    old=read(result)
                    if all(sha(folder/f)==v for f,v in old['outputs'].items()):continue
                    raise ValueError('Modified take: preserve evidence and change revision')
                if (folder/'job.json').exists():
                    print('Interrupted or failed take; inspect log and increment revision',ident)
                    continue
                if pool:
                    with pool.lease():pool.preflight(model)
                dump(folder/'job.json',job)
                event('started',take=ident,job=job)
                start=time.monotonic()
                try:
                    with (folder/'run.log').open('w',encoding='utf-8') as log:
                        for phase,python in [('synth',model.get('python',sys.executable)),('qa',cfg.get('qa_python',sys.executable))]:
                            if pool:
                                with pool.lease():
                                    pool.run(phase,python,folder,job,log)
                                    if phase=='synth' and (model.get('device')=='cuda' or model.get('layers')):
                                        pool.stop('synth')
                                continue
                            subprocess.run([python,'-X','utf8',str(HERE/'worker.py'),phase,str(folder)],
                                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=cfg.get('timeout_seconds',1800))
                    qa=read(folder/'qa.json')
                    n=0 if model['engine']=='silero' else leak(qa['asr'],ref['text'],c['spoken'])
                    if n:qa['issues'].append('reference_tail')
                    qa['leaked_tokens']=n
                    outputs={p.name:sha(p) for p in folder.iterdir() if p.suffix in ('.wav','.mp3','.json')}
                    data=dict(take=ident,cue=c['id'],revision=c['revision'],scene=versions[c['id']],model=name,
                        speaker=c['speaker'],channel=c['channel'],seconds_elapsed=time.monotonic()-start,outputs=outputs,qa=qa)
                    dump(result,data)
                    event('evaluated',**data)
                except Exception as exc:
                    event('failed',take=ident,error=str(exc))
                    print('Failed',folder,exc,file=sys.stderr)
                    if pool and isinstance(exc,(BlockingIOError,MemoryError)):raise
                time.sleep(max(cfg.get('cooldown_seconds',15),pool.policy['other_stage_cooldown_seconds'] if pool and pool.guard else 0))
    events=[json.loads(line) for line in history.read_text('utf-8').splitlines()] if history.exists() else []
    rows={e['take']:e for e in events if e['event']=='evaluated' and e['scene']==versions.get(e['cue'])}
    if args.action=='feedback':
        if not args.by or not args.note or args.take not in rows:parser.error('Current take, --by and --note required')
        event('feedback',take=args.take,by=args.by,note=args.note,cue=rows[args.take]['cue'])
        return
    groups=defaultdict(list)
    for row in rows.values():groups[row['cue']].append(row)
    if args.action=='pick':
        if not args.by or not args.note:parser.error('--by and --note required')
        row=rows[args.take]
        if row['qa']['issues']:raise ValueError('Unresolved QA issues')
        jobs=read(Path('takes')/args.take/'job.json')
        if key(jobs)!=args.take or any(sha(p)!=v for p,v in jobs['hashes'].items()):raise ValueError('Changed input')
        folder=Path('takes')/args.take
        if any(sha(folder/f)!=v for f,v in row['outputs'].items()):raise ValueError('Take changed')
        dest=Path('selected')/args.take
        dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(folder/'final.mp3',dest/'final.mp3')
        cue=next(c for c in cues if c['id']==row['cue'])
        decision=dict(take=args.take,by=args.by,note=args.note,model=row['model'],cue=row['cue'],scene=row['scene'],
                      speaker=row['speaker'],channel=row['channel'],caption=cue['caption'],revision=cue['revision'],
                      duration_ms=round(row['qa']['seconds']*1000),target=cue.get('target'),qa_sha256=row['outputs']['qa.json'],
                      destination=str(dest/'final.mp3'),sha256=sha(dest/'final.mp3'))
        event('picked',**decision)
        events.append(dict(decision,event='picked'))
    picks={e['cue']:e for e in events if e['event']=='picked' and e['scene']==versions.get(e['cue'])}
    for pick in picks.values():
        if sha(pick['destination'])!=pick['sha256']:raise ValueError('Selected file modified')
    report=[]
    for c in cues:
        ranked=sorted(groups[c['id']],key=lambda r:r['qa']['score'],reverse=True)
        good=[r for r in ranked if not r['qa']['issues']]
        gap=good[0]['qa']['score']-good[1]['qa']['score'] if len(good)>1 else None
        report.append(dict(cue=c['id'],suggested=good[0]['take'] if good else None,
            review=not good or gap is None or gap<cfg['qa']['margin'] or any(r['qa']['warnings'] for r in good[:1]),
            picked=picks.get(c['id']),ranked=ranked))
    stats=defaultdict(lambda:dict(evaluated=0,passed=0,picked=0))
    for row in rows.values():
        stat=stats[' / '.join([row['speaker'],row['channel'],row['model']])]
        stat['evaluated']+=1
        stat['passed']+=int(not row['qa']['issues'])
        stat['picked']+=int(picks.get(row['cue'],{}).get('take')==row['take'])
    dump(Path('report.json'),dict(cues=report,by_voice=stats))
    dump(Path('delivery.json'),list(picks.values()))
    print('Evaluated',len(rows),'Selected',len(picks),'See report.json')

if __name__=='__main__':main()

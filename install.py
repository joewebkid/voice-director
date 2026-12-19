"""Install the skill, selected engines and shared checks into a user profile."""
import argparse, json, os, shutil, subprocess, sys, tempfile, venv
from pathlib import Path
SOURCE=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE/'scripts'))
from catalog import MODELS,weights,fetch
from director import read,dump,sha

S2_REV='2c33261938da1a41d713768b1b391b4d368d7d2c'
PROFILES={
    'qa':['filelock','numpy<2','soundfile','praat-parselmouth','faster-whisper','speechbrain==1.0.3',
          'huggingface-hub<1','torch==2.5.1','torchaudio==2.5.1','imageio-ffmpeg'],
    'f5':['f5-tts==1.1.10','torch==2.5.1','torchaudio==2.5.1','torchvision==0.20.1',
          'transformers==4.57.3','x-transformers==1.31.14'],
    'accent':['ruaccent==1.5.8.3','num2words','filelock','numpy<2','transformers<5','huggingface-hub<1']
}
def command(*args,**kw):
    return subprocess.run(list(map(str,args)),check=True,**kw)

def choose(ids,ask=input):
    if ids is None:
        for i,(name,model) in enumerate(MODELS.items(),1):
            print(i,name,model[0])
        if not sys.stdin.isatty() and ask is input:
            raise SystemExit('Choose model IDs explicitly with --models. No changes were made.')
        ids=ask('Номера или имена через запятую / Model numbers or IDs: ').replace(',',' ').split()
    ids=[list(MODELS)[int(n)-1] if n.isdecimal() and 1<=int(n)<=len(MODELS) else n for n in ids]
    if not ids or len(ids)!=len(set(ids)) or any(n not in MODELS for n in ids):
        raise SystemExit('Select one or more distinct IDs: '+', '.join(MODELS))
    return ids

def python_in(folder):
    return folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')

def environment(root,profile):
    folder=root/'envs'/profile
    py=python_in(folder)
    if not py.exists():
        if sys.version_info[:2] in [(3,10),(3,11)]:
            venv.create(folder,with_pip=True)
        else:
            tools=root/'bootstrap'
            if not python_in(tools).exists():venv.create(tools,with_pip=True)
            helper=python_in(tools)
            command(helper,'-m','pip','install','uv')
            command(helper,'-m','uv','venv','--python','3.11','--seed',folder)
    packages=PROFILES[profile]
    marker=folder/'ready.json'
    if not marker.exists() or read(marker)!=packages:
        command(py,'-m','pip','install',*packages)
        command(py,'-m','pip','check')
        (folder/'versions.txt').write_bytes(subprocess.check_output([str(py),'-m','pip','freeze']))
        dump(marker,packages)
    return str(py)

def build_s2(root):
    src=root/'s2.cpp'
    target=src/'build'
    receipt=root/'s2-build.json'
    if receipt.exists():
        binary=read(receipt)
        exe=Path(binary['path'])
        if binary['commit']==S2_REV and exe.is_file() and sha(exe)==binary['sha256']:
            command(exe,'--help',stdout=subprocess.DEVNULL)
            return str(exe)
    if not (src/'.git').exists():
        command('git','clone','--no-checkout','https://github.com/rodrigomatta/s2.cpp.git',src)
    if not (src/'CMakeLists.txt').exists():command('git','checkout','--detach',S2_REV,cwd=src)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()!=S2_REV:
        raise ValueError('Unexpected s2.cpp revision. Use a separate profile.')
    command('git','submodule','update','--init','--depth','1',cwd=src)
    if not shutil.which('cmake'):
        py=python_in(root/'envs'/'tools')
        if not py.exists():venv.create(py.parent.parent,with_pip=True)
        command(py,'-m','pip','install','cmake')
        os.environ['PATH']=str(py.parent)+os.pathsep+os.environ['PATH']
    command('cmake','-S',src,'-B',target,'-DCMAKE_BUILD_TYPE=Release')
    command('cmake','--build',target,'--config','Release','--target','s2','--parallel','1')
    exe=next(target.rglob('s2.exe' if os.name=='nt' else 's2'))
    if os.name=='nt':
        for dll in target.rglob('ggml*.dll'):
            if dll.parent!=exe.parent:shutil.copy2(dll,exe.parent/dll.name)
    command(exe,'--help',stdout=subprocess.DEVNULL)
    dump(receipt,dict(path=str(exe),commit=S2_REV,sha256=sha(exe)))
    return str(exe)

def shared(root,subdir,repo,rev,files):
    folder=root/'models'/subdir
    for f in files:fetch(repo,rev,f,folder)
    return str(folder)

def prepare(root,ids,reuse=None):
    cfg=read(SOURCE/'examples/local.json')
    cfg['models']={}
    cfg['selected_models']=ids
    cfg['operator']=os.getenv('USERNAME') or os.getenv('USER') or 'editor'
    if reuse:
        pipeline=reuse/'voice_pipeline'
        qa=str(python_in(reuse/'.voice_eval_env'))
        cfg.update(qa_python=qa,accent_python=qa,ffmpeg=str(pipeline/'bin/ffmpeg.exe'),
                   lock=str(pipeline/'runs/gof2_low_load.lock'),accent_options=dict(workdir=str(pipeline/'models/ruaccent')))
        cfg['qa'].update(asr=str(pipeline/'models/whisper-large-v3-turbo-ct2'),
            speaker=str(pipeline/'models/ecapa-voxceleb/embedding_model.ckpt'),
            meter2=str(pipeline/'runs/gof1_20261202/meter2'))
        extra=root/'extra'
        cfg['extra_paths']=[str(extra),str(reuse/'.venv/Lib/site-packages')]
        if not (extra/'num2words').is_dir():
            command(qa,'-m','pip','install','--target',extra,'num2words')
    else:
        qa=environment(root,'qa')
        cfg.update(qa_python=qa,accent_python=environment(root,'accent'))
        cfg['ffmpeg']=shutil.which('ffmpeg') or subprocess.check_output(
            [qa,'-c','import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())'],text=True).strip()
        cfg['qa']['asr']=shared(root,'asr','Systran/faster-whisper-base','ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66',
                                 ['config.json','model.bin','tokenizer.json','vocabulary.txt'])
        sp=shared(root,'speaker','speechbrain/spkrec-ecapa-voxceleb','0f99f2d0ebe89ac095bcc5903c4dd8f72b367286',['embedding_model.ckpt'])
        cfg['qa']['speaker']=str(Path(sp)/'embedding_model.ckpt')
        command(cfg['accent_python'],'-c',"from ruaccent import RUAccent; a=RUAccent(); a.load(omograph_model_size='turbo3.1',use_dictionary=True,tiny_mode=False,device='CPU')")
    if any(MODELS[n][1] in ('f5','espeech') for n in ids):
        f5=str(python_in(reuse/'.f5_local_env')) if reuse else environment(root,'f5')
        voc=str(reuse/'.f5_repair_models/vocos') if reuse else shared(root,'vocos','charactr/vocos-mel-24khz',
            '0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21',['config.yaml','pytorch_model.bin'])
    if any(MODELS[n][1]=='s2' for n in ids):
        binary=build_s2(root)
    for n in ids:
        if n=='baseline' and reuse:
            folder=reuse/'.f5_repair_models/f5'
            _,engine,repo,rev,path,digest,vocab=MODELS[n]
            if sha(folder/path)!=digest:raise ValueError('F5 V2 checksum mismatch')
            m=dict(engine=engine,weights=str(folder/path),vocab=str(folder/vocab),device='cpu',seed=42,revision=rev,repository=repo)
        else:m=weights(root,n)
        if m['engine']=='s2':m.update(binary=binary,build=S2_REV)
        elif m['engine']=='silero':m.update(python=qa)
        else:m.update(python=f5,vocoder=voc)
        cfg['models'][n]=m
    return cfg

def check(cfg):
    os.environ['PATH']=str(Path(cfg['ffmpeg']).parent)+os.pathsep+os.environ['PATH']
    command(cfg['ffmpeg'],'-version',stdout=subprocess.DEVNULL)
    extra=repr(cfg.get('extra_paths',[]))
    command(cfg['qa_python'],'-c',f"import sys;sys.path.extend({extra});import filelock, soundfile, parselmouth, faster_whisper, speechbrain.lobes.models.ECAPA_TDNN")
    command(cfg['accent_python'],'-c',f"import sys;sys.path.extend({extra});from ruaccent import RUAccent;import num2words")
    files=[Path(cfg['qa']['speaker']),Path(cfg['qa']['asr'])/'model.bin']
    verified=set()
    for m in cfg['models'].values():
        files.append(Path(m['weights']))
        if m['engine']=='s2':
            files.append(Path(m['tokenizer']))
            command(m['binary'],'--help',stdout=subprocess.DEVNULL)
        elif m['engine']!='silero':
            if m['python'] not in verified:
                command(m['python'],'-c','from f5_tts.api import F5TTS; from f5_tts.model import DiT')
                verified.add(m['python'])
            files.extend([Path(m['vocab']),Path(m['vocoder'])/'pytorch_model.bin',Path(m['vocoder'])/'config.yaml'])
    for f in files:
        if not f.is_file() or not f.stat().st_size:raise FileNotFoundError(f)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',help=', '.join(MODELS))
    parser.add_argument('--add',action='store_true',help='Keep installed IDs and add the chosen models')
    parser.add_argument('--home',type=Path,default=Path(os.environ.get('VOICE_DIRECTOR_HOME',Path.home()/'.voice-director')))
    parser.add_argument('--reuse',type=Path,help='Existing Windows voice_extract workspace')
    parser.add_argument('--project',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--check',action='store_true',help='Check the saved installation without downloading')
    args=parser.parse_args()
    if args.list:
        for name,value in MODELS.items():print(name,value[0])
        return
    root=args.home.resolve()
    if args.check:
        cfg=read(root/'profile.json')
        check(cfg)
        for n,m in cfg['models'].items():
            if sha(m['weights'])!=m.get('sha256',MODELS[n][5]):raise ValueError('Weight checksum mismatch: '+n)
        print('Verified:',', '.join(cfg['selected_models']))
        return
    ids=choose(args.models)
    if (root/'profile.json').exists():
        existing_profile=read(root/'profile.json')
        if args.add:
            ids=list(dict.fromkeys(existing_profile.get('selected_models',[])+ids))
        if not args.reuse and existing_profile.get('reuse_directory'):
            args.reuse=Path(existing_profile['reuse_directory'])
    target=Path(os.environ.get('CODEX_HOME',Path.home()/'.codex'))/'skills'/'voice-director'
    print('Selected:',len(ids),', '.join(ids),'Home:',root)
    if args.dry_run:return
    if target.exists() and SOURCE!=target.resolve() and (not (target/'install.py').exists() or sha(target/'install.py')!=sha(__file__)):
        raise SystemExit('Existing skill differs. Update its checkout or run its own install.py.')
    root.mkdir(parents=True,exist_ok=True)
    cfg=prepare(root,ids,args.reuse.resolve() if args.reuse else None)
    if args.reuse:cfg['reuse_directory']=str(args.reuse.resolve())
    check(cfg)
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage=Path(temp)/'voice-director'
            for name in ['scripts','examples','SKILL.md','README.md','README.ru.md','install.py']:
                src=SOURCE/name
                if src.is_dir():shutil.copytree(src,stage/name,ignore=shutil.ignore_patterns('__pycache__'))
                else:shutil.copy2(src,stage/name)
            stage.rename(target)
    dump(root/'profile.json',cfg)
    if args.project:
        existing=args.project/'local.json'
        if existing.exists():
            old=read(existing)
            shutil.copyfile(existing,args.project/('local.backup-'+sha(existing)[:12]+'.json'))
            for name in ('operator','cooldown_seconds','timeout_seconds','lock'):
                if name in old:cfg[name]=old[name]
            for name in ('margin','text_min','voice_min'):
                if name in old['qa']:cfg['qa'][name]=old['qa'][name]
            dump(existing,cfg)
        command(sys.executable,SOURCE/'scripts/director.py','init',args.project,
                env=dict(os.environ,VOICE_DIRECTOR_HOME=str(root)))
    print('Ready:',root/'profile.json')

if __name__=='__main__':main()

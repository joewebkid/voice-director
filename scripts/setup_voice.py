"""Create isolated environments outside the skill. No synthesis or game deployment."""
import argparse, json, os, shutil, subprocess, sys, venv
from pathlib import Path
from director import read,dump,HERE

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('project',type=Path)
    parser.add_argument('--install',nargs='+',choices=['qa','f5','accent'])
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--fetch-rl',action='store_true',help='Download ESpeech RL-V2 checkpoint and matching vocabulary')
    args=parser.parse_args()
    root=args.project.resolve()
    cfg=read(root/'local.json')
    os.chdir(root)
    if not shutil.which(os.getenv('FFMPEG','ffmpeg')):parser.error('Install FFmpeg or set FFMPEG to its executable')
    profiles={'qa':['filelock','numpy<2','soundfile','praat-parselmouth','faster-whisper','speechbrain==1.0.3','huggingface-hub<1','torch==2.5.1','torchaudio==2.5.1'],
              'f5':['f5-tts==1.1.10','torch==2.5.1','torchaudio==2.5.1','torchvision==0.20.1','transformers==4.57.3','x-transformers==1.31.14'],
              'accent':['ruaccent==1.5.8.3','num2words','filelock','numpy<2','transformers<5']}
    modules={'qa':'import filelock, soundfile, parselmouth, faster_whisper, speechbrain.inference.speaker',
             'f5':'from f5_tts.api import F5TTS','accent':'from ruaccent import RUAccent; import num2words'}
    if args.install and sys.version_info[:2] not in [(3,10),(3,11)]:
        parser.error('Use Python 3.10 or 3.11 for isolated ML environments')
    for name in args.install or []:
        folder=root/'.envs'/name
        venv.create(folder,with_pip=True)
        py=folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        subprocess.run([py,'-m','pip','install',*profiles[name]],check=True)
        subprocess.run([py,'-c',modules[name]],check=True)
        (folder/'versions.txt').write_bytes(subprocess.check_output([py,'-m','pip','freeze']))
        if name=='f5':
            for m in cfg['models'].values():
                if m['engine'] in ('f5','espeech'):m['python']=str(py)
        else:cfg[name+'_python']=str(py)
        dump(root/'local.json',cfg)
    if args.fetch_rl:
        py=cfg['models']['rl']['python']
        subprocess.run([py,'-c',"from huggingface_hub import snapshot_download; snapshot_download('ESpeech/ESpeech-TTS-1_RL-V2',allow_patterns=['espeech_tts_rlv2.pt','vocab.txt'],local_dir='models')"],check=True)
    if args.check:
        missing=[]
        for name,m in cfg['models'].items():
            for field in ('weights','binary','vocab','python'):
                if field in m and not Path(m[field]).is_file():missing.append(name+'.'+field)
        for name,v in read(root/'scene.json')['voices'].items():
            if not Path(v['audio']).is_file():missing.append(name+'.audio')
        for name in ('qa','accent'):
            py=cfg.get(name+'_python',sys.executable)
            subprocess.run([py,'-c',modules[name]],check=True)
        if missing:raise SystemExit('Missing inputs: '+', '.join(missing))
        print('Configured paths and imports OK. Inference still requires a voice test.')

if __name__=='__main__':main()

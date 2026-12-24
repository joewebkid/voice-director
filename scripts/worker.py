"""Run inside the selected engine or evaluation environment."""
import os, re, sys, subprocess, wave, difflib, math
from pathlib import Path
from director import read, dump, words, sha

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','METER2_THREADS'):
    os.environ[name]='1'

import time, json, traceback, threading
cache={}
timing={}
def load(name,create):
    if name not in cache:
        start=time.monotonic()
        cache[name]=create()
        timing[name]=time.monotonic()-start
    return cache[name]

def serve(phase):
    from runtime_config import identity as cache_identity,stage_hashes
    if phase=='qa':sys.path.extend(read('local.json').get('extra_paths',[]))
    identity=None
    while True:
        timer=threading.Timer(float(os.environ['VD_IDLE']),os._exit,args=(0,))
        timer.daemon=True
        timer.start()
        line=sys.stdin.readline()
        timer.cancel()
        if not line:
            if 'fish' in cache:
                cache['fish'].stdin.close()
                cache['fish'].wait()
            return
        folder,status=map(Path,json.loads(line))
        try:
            job=read(folder/'job.json')
            for f,h in stage_hashes(phase,job).items():
                if sha(f)!=h:raise ValueError('Changed input '+f)
            tag=cache_identity(phase,job)
            if identity!=tag:
                if 'fish' in cache:
                    cache['fish'].stdin.close()
                    cache['fish'].wait()
                cache.clear()
                identity=tag
            timing.clear()
            begin=time.monotonic()
            {'synth':synth,'qa':evaluate}[phase](folder,job)
            dump(status,dict(wall=time.monotonic()-begin,loads=timing))
        except Exception as exc:
            traceback.print_exc()
            dump(status,dict(error=str(exc)))
            return

def ff(*args):
    subprocess.run([os.environ.get('FFMPEG','ffmpeg'),'-nostdin','-v','error','-y','-threads','1',
                    '-filter_threads','1',*map(str,args)],check=True)

def optimize(model,vocoder,m):
    import torch
    if hasattr(model,'_director_ready'):return
    model._director_ready=True
    if m.get('compile'):
        model.transformer=torch.compile(model.transformer,dynamic=True)
    if m.get('precision')=='fp16':
        if m['device']!='cuda':raise ValueError('fp16 requires CUDA')
        model.half()
        model.mel_spec.float()
    if m.get('vocos_cpu'):vocoder.cpu()
    decode=vocoder.decode
    def measured(x):
        if x.is_cuda:torch.cuda.synchronize()
        start=time.monotonic()
        result=decode(x.cpu() if m.get('vocos_cpu') else x)
        if result.is_cuda:torch.cuda.synchronize()
        timing['decode']=time.monotonic()-start
        return result
    vocoder.decode=measured
    mel=model.mel_spec.forward
    def reference(x):
        previous=cache.get('mel')
        if previous is None or not torch.equal(previous[0],x):
            cache['mel']=(x.detach().clone(),mel(x))
        return cache['mel'][1].clone()
    model.mel_spec.forward=reference
    import f5_tts.model.cfm as cfm
    from functools import lru_cache
    original=cfm.list_str_to_idx
    @lru_cache(maxsize=32)
    def tokens(text,padding):
        import json
        return original(json.loads(text),model.vocab_char_map,padding)
    def convert(text,vocab,*args,**kwargs):
        if args or kwargs or vocab is not model.vocab_char_map:return original(text,vocab,*args,**kwargs)
        return tokens(json.dumps(text),-1).clone()
    cfm.list_str_to_idx=convert

def load_espeech(loader,architecture,params,model,optimized):
    # The checkpoint includes training weights as well as EMA weights.
    # Materialize only the selected network on a small GPU.
    device=model['device']
    stage=optimized and device.startswith('cuda')
    network=loader(architecture,params,model['weights'],vocab_file=model['vocab'],
                   device='cpu' if stage else device)
    if stage:
        if model.get('precision')=='fp16':
            network.half()
            network.mel_spec.float()
        network.to(device)
    return network

def fish_request(args,prompt,m,text,out):
    if any(c in text for c in ('\r','\n','\x00')):raise ValueError('Pipe accepts one line')
    proc=cache.get('fish')
    if proc is None:
        proc=subprocess.Popen(args+prompt,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            env=dict(os.environ,VD_PIPE=str(int(m.get('seed',42)))))
        cache['fish']=proc
    else:timing['fish_reused']=True
    proc.stdin.write((text+'\n'+str(out)+'\n').encode())
    proc.stdin.flush()
    for line in proc.stdout:
        if line.strip()==b'VD_DONE':
            if not out.is_file() or out.stat().st_size<=44:raise RuntimeError('Empty Fish response')
            return
        print(line.decode('utf8','replace').rstrip())
    raise RuntimeError('Fish pipe closed')

def synth(folder,j):
    m,c,r=j['model'],j['cue'],j['ref']
    threads=j.get('optimized',{}).get('threads',1)
    if threads not in (1,2,4,6):raise ValueError('Unsupported thread count')
    ref=folder/'ref.wav'
    if m['engine']!='silero':
        if 'pcm' in cache:ref.write_bytes(cache['pcm'])
        else:
            ff('-i',r['audio'],'-ac',1,'-ar',24000,'-c:a','pcm_s16le',ref)
            if j.get('optimized'):cache['pcm']=ref.read_bytes()
        with wave.open(str(ref)) as w:
            duration=w.getnframes()/w.getframerate()
        if not .7<=duration<=11.5 or not r['text'].strip():
            raise ValueError('Prepare a complete, transcribed reference of 0.7–11.5 s')
    out=folder/'raw.wav'
    engine=m['engine']
    if engine=='silero':
        import torch, soundfile as sf
        torch.set_num_threads(1)
        voice=r.get('silero_voice')
        if voice not in ('aidar','baya','kseniya','xenia','eugene'):
            raise ValueError('Choose silero_voice explicitly in the speaker entry')
        if sha(m['weights'])!=m['sha256']:raise ValueError('Changed Silero file')
        model=torch.package.PackageImporter(m['weights']).load_pickle('tts_models','model')
        model.to(torch.device('cpu'))
        y=model.apply_tts(text=c['spoken'],speaker=voice,sample_rate=24000)
        sf.write(out,y.detach().cpu().numpy(),24000)
    elif engine=='s2':
        text=c.get('directed',c['spoken'])
        if re.sub(r'\[[^][]+\]','',text).split()!=c['spoken'].split():
            raise ValueError('Directions changed the words')
        from director import key
        args=[str(Path(m['binary']).resolve()),'--model',m['weights'],'--threads',str(threads),
              '--tokenizer',m.get('tokenizer',str(Path(m['weights']).with_name('tokenizer.json'))),
              '--gpu-layers',str(m.get('layers',0))]
        if m.get('layers'):
            backend=m.get('backend','cuda')
            if backend not in ('cuda','vulkan'):raise ValueError(backend)
            args+=['--'+backend,'0','--codec-cpu']
            lib=j.get('optimized',{}).get('fish_cuda_bin')
            if lib and lib not in os.environ['PATH'].split(os.pathsep):
                os.environ['PATH']=lib+os.pathsep+os.environ['PATH']
        prompt=['--prompt-audio',str(ref),'--prompt-text',r['text']]
        if j.get('optimized'):
            base=Path('.voice-cache').resolve()
            base.mkdir(exist_ok=True)
            ident=key([j['hashes'],j['worker'],m,r,sha(ref)])
            profile=base/(ident+'.s2voice')
            receipt=profile.with_suffix('.sha256')
            args+=['--voice-dir',str(base),'--voice',ident]
            if profile.exists() and receipt.exists() and receipt.read_text()==sha(profile):
                prompt=[]
                timing['fish_profile_hit']=True
            else:prompt+=['--save-voice']
        if m.get('pipe') and j.get('optimized'):fish_request(args,prompt,m,text,out)
        else:subprocess.run(args+prompt+['--text',text,'--output',str(out)],check=True)
        if j.get('optimized') and prompt:
            if not profile.is_file():raise RuntimeError('No Fish voice profile saved')
            receipt.write_text(sha(profile))
    elif engine in ('f5','espeech'):
        import soundfile as sf
        import torch
        torch.set_num_threads(threads)
        speed=c.get('speed',m.get('speed',1.))
        if not isinstance(speed,(float,int)) or not math.isfinite(speed) or speed<=0:
            raise ValueError('Invalid speech speed')
        options=dict(speed=speed,nfe_step=m.get('steps',32),cfg_strength=2.)
        if engine=='f5':
            from f5_tts.api import F5TTS
            model=load('f5',lambda:F5TTS(model=m.get('architecture','F5TTS_v1_Base'),ckpt_file=m['weights'],
                        vocab_file=m['vocab'],device=m['device'],vocoder_local_path=m.get('vocoder')))
            if j.get('optimized'):optimize(model.ema_model,model.vocoder,m)
            y,sr,_=model.infer(ref_file=str(ref),ref_text=r['text'],gen_text=c['marked'],
                               seed=m.get('seed',42),**options)
        else:
            from f5_tts.model import DiT
            from f5_tts.infer.utils_infer import load_model,load_vocoder,infer_process,preprocess_ref_audio_text
            from f5_tts.model.utils import seed_everything
            seed_everything(m.get('seed',42))
            arch=dict(dim=1024,depth=22,heads=16,ff_mult=2,text_dim=512,conv_layers=4)
            model=load('espeech',lambda:load_espeech(load_model,DiT,arch,m,j.get('optimized')))
            vocoder=load('vocos',lambda:load_vocoder(is_local=bool(m.get('vocoder')),local_path=m.get('vocoder',''),device=m['device']))
            if j.get('optimized'):optimize(model,vocoder,m)
            audio,transcript=preprocess_ref_audio_text(str(ref),r.get('marked',r['text']))
            y,sr,_=infer_process(audio,transcript,c['marked'],model,vocoder,device=m['device'],**options)
        sf.write(out,y,sr)
    else:
        raise ValueError(engine)

def render(folder,channel):
    radio='highpass=f=300:poles=2,lowpass=f=3500:poles=2,acompressor=threshold=0.1:ratio=3:attack=5:release=65'
    if channel=='radio' and (folder/'ref.wav').exists():
        ff('-i',folder/'ref.wav','-af',radio,folder/'matched.wav')
    filters=(radio+',' if channel=='radio' else '')+'loudnorm=I=-18:TP=-2:LRA=9'
    ff('-i',folder/'raw.wav','-af',filters,'-ac',1,'-ar',44100,'-c:a','libmp3lame','-b:a','128k',folder/'final.mp3')
    ff('-i',folder/'final.mp3','-ac',1,'-ar',24000,folder/'decoded.wav')

def metrics(folder,j,heard,voice,raw_voice,stress):
    import numpy as np
    import soundfile as sf
    import parselmouth
    c,p=j['cue'],j['policy']
    x,sr=sf.read(folder/'decoded.wav')
    target=' '.join(words(c['spoken']))
    actual=' '.join(words(heard))
    sim=difflib.SequenceMatcher(None,target,actual,autojunk=False).ratio()
    issues=[]; warnings=[]
    if not actual or sim<p['text_min']:issues.append('transcript')
    if re.search('[a-z]',actual) and not re.search('[a-z]',target):issues.append('unexpected_latin')
    if actual.split()[-1:]!=target.split()[-1:]:issues.append('ending')
    if voice is None:warnings.append('stock_voice_no_similarity')
    elif min(voice,raw_voice)<p['voice_min']:issues.append('voice')
    peak=float(np.max(np.abs(x)))
    if not .03<peak<.999:issues.append('level')
    if np.max(np.abs(x[-int(.02*sr):]))>.04:warnings.append('inspect_tail')
    if c['channel']=='radio':
        power=np.abs(np.fft.rfft(x))**2
        freq=np.fft.rfftfreq(len(x),1/sr)
        if power[(freq<200)|(freq>4800)].sum()>.10*power.sum():issues.append('radio_band')
    pace=len(re.findall('[аеёиоуыэюя]',target))/(len(x)/sr)
    if not 2<=pace<=9:warnings.append('pace')
    pitch=parselmouth.Sound(x,sr).to_pitch(pitch_floor=60,pitch_ceiling=500).selected_array['frequency']
    f=pitch[pitch>0]
    span=float(12*math.log2(np.percentile(f,90)/np.percentile(f,10))) if len(f)>5 else 0
    if '?' in c['spoken']:
        warnings.append('check_question' if span>=2.5 else 'flat_question')
    if stress is None: warnings.append('stress_unverified')
    elif stress:issues.append('stress_or_alignment')
    return dict(asr=heard,similarity=sim,voice=voice,raw_voice=raw_voice,peak=peak,seconds=len(x)/sr,
                syllables_per_sec=pace,pitch_span_st=span,stress_flags=stress,issues=issues,warnings=warnings,
                score=round(.55*sim+.30*(voice or 0)+.15*(raw_voice or 0),5))

def stress_index(token,marked_index):
    explicit=marked_index(token)
    word=token.lower()
    if explicit is None and word.count('ё')==1 and '-' not in word:
        return len(re.findall('[аеёиоуыэюя]',word.split('ё')[0]))
    return explicit

def transcribe(asr,folder):
    segments,_=asr.transcribe(str(folder/'decoded.wav'),language='ru',condition_on_previous_text=False)
    return ' '.join(s.text.strip() for s in segments)

def cuda_whisper(folder):
    # This process owns the entire CUDA context and exits before CPU scoring.
    sys.path.extend(read('local.json').get('extra_paths',[]))
    job=read(folder/'job.json')
    lib=job['optimized'].get('cuda_bin')
    handle=None
    if lib:
        os.environ['PATH']=lib+os.pathsep+os.environ.get('PATH','')
        if os.name=='nt':handle=os.add_dll_directory(lib)
    from faster_whisper import WhisperModel
    asr=WhisperModel(job['policy']['asr'],device='cuda',compute_type='int8_float32',cpu_threads=1)
    if asr.model.device!='cuda':raise RuntimeError('Whisper CUDA unavailable')
    dump(folder/'asr-cuda.json',dict(device=asr.model.device,compute=asr.model.compute_type,
                                    text=transcribe(asr,folder)))

def recognize(folder,j):
    if j.get('optimized',{}).get('whisper_cuda'):
        start=time.monotonic()
        result=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'whisper',str(folder)])
        timing['asr_cuda_seconds']=time.monotonic()-start
        if result.returncode==0:
            timing['asr_device']='cuda'
            return read(folder/'asr-cuda.json')['text']
        timing['cuda_error']=result.returncode
        print('CUDA ASR failed, using CPU INT8',flush=True)
    from faster_whisper import WhisperModel
    timing['asr_device']='cpu'
    asr=load('whisper',lambda:WhisperModel(j['policy']['asr'],device='cpu',compute_type='int8',cpu_threads=1))
    return transcribe(asr,folder)

def evaluate(folder,j):
    import torch, soundfile as sf
    torch.set_num_threads(1)
    import torchaudio
    c,p=j['cue'],j['policy']
    render(folder,c['channel'])
    heard=recognize(folder,j)
    stock=j['model']['engine']=='silero'
    if stock:pass
    elif Path(p['speaker']).is_file():
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.lobes.features import Fbank
        from speechbrain.processing.features import InputNormalization
        def speaker():
            network=ECAPA_TDNN(input_size=80,channels=[1024,1024,1024,1024,3072],
                kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192).eval()
            network.load_state_dict(torch.load(p['speaker'],map_location='cpu',weights_only=True))
            bank=Fbank(n_mels=80)
            normalize=InputNormalization(norm_type='sentence',std_norm=False)
            return network,bank,normalize
        network,bank,normalize=load('ecapa',speaker)
        def encode(wav):
            with torch.inference_mode():return network(normalize(bank(wav),torch.ones(1)))
    else:
        from speechbrain.inference.speaker import EncoderClassifier
        encode=EncoderClassifier.from_hparams(source=p['speaker'],savedir='.cache/speaker').encode_batch
    def emb(name):
        reference=name in ('ref.wav','matched.wav')
        cache_key=('embedding',sha(folder/name)) if reference else None
        if reference and cache_key in cache:return cache[cache_key]
        x,sr=sf.read(folder/name,dtype='float32',always_2d=True)
        mono=torch.from_numpy(x.mean(axis=1)).unsqueeze(0)
        value=encode(torchaudio.functional.resample(mono,sr,16000)).flatten()
        if reference:
            keys=[k for k in cache if isinstance(k,tuple) and k[0]=='embedding']
            if len(keys)>=32:cache.pop(keys[0])
            cache[cache_key]=value
        return value
    def cosine(a,b):
        v=float(torch.cosine_similarity(emb(a),emb(b),dim=0))
        if not math.isfinite(v):raise ValueError('Invalid voice embedding')
        return v
    raw=None if stock else cosine('raw.wav','ref.wav')
    voice=None if stock else cosine('decoded.wav','matched.wav' if c['channel']=='radio' else 'ref.wav')
    flags=None
    if p.get('meter2'):
        base=Path(p['meter2']).resolve()
        os.environ.update(METER2_CTC=str(base/'ctc'),METER2_HEAD=str(base/'head.pt'))
        if str(base) not in sys.path:sys.path.insert(0,str(base))
        import meter2
        x,sr=sf.read(folder/'decoded.wav',dtype='float32')
        measured=meter2.judge(x,sr,c['marked'])
        tokens=re.findall(r'[+а-яё-]+',c['marked'],re.I)
        if len(tokens)!=len(measured):raise ValueError('Stress alignment mismatch')
        flags=[]
        for token,w in zip(tokens,measured):
            if len(re.findall('[аеёиоуыэюя]',token,re.I))<2:continue
            desired=stress_index(token,meter2.marked_index)
            if desired is None or w.get('best')!=desired or w.get('align',0)<.5:flags.append(token)
    dump(folder/'qa.json',metrics(folder,j,heard,voice,raw,flags))

if __name__=='__main__':
    if sys.argv[1:2]==['whisper']:
        cuda_whisper(Path(sys.argv[2]))
        sys.exit()
    if sys.argv[1:2]==['serve']:
        serve(sys.argv[2])
        sys.exit()
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['synth','qa'])
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    phase,folder=args.phase,args.folder
    if phase=='qa':sys.path.extend(read('local.json').get('extra_paths',[]))
    job=read(folder/'job.json')
    for f,h in job['hashes'].items():
        if sha(f)!=h:raise ValueError('Changed input '+f)
    {'synth':synth,'qa':evaluate}[phase](folder,job)

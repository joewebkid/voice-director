"""Run inside the selected engine or evaluation environment."""
import os, re, sys, subprocess, wave, difflib, math
from pathlib import Path
from director import read, dump, words, sha

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','METER2_THREADS'):
    os.environ[name]='1'

def ff(*args):
    subprocess.run([os.environ.get('FFMPEG','ffmpeg'),'-nostdin','-v','error','-y','-threads','1',
                    '-filter_threads','1',*map(str,args)],check=True)

def synth(folder,j):
    m,c,r=j['model'],j['cue'],j['ref']
    ref=folder/'ref.wav'
    ff('-i',r['audio'],'-ac',1,'-ar',24000,'-c:a','pcm_s16le',ref)
    with wave.open(str(ref)) as w:
        duration=w.getnframes()/w.getframerate()
    if not .7<=duration<=11.5 or not r['text'].strip():
        raise ValueError('Prepare a complete, transcribed reference of 0.7–11.5 s')
    out=folder/'raw.wav'
    engine=m['engine']
    if engine=='s2':
        text=c.get('directed',c['spoken'])
        if re.sub(r'\[[^][]+\]','',text).split()!=c['spoken'].split():
            raise ValueError('Directions changed the words')
        subprocess.run([str(Path(m['binary']).resolve()),'--model',m['weights'],'--threads','1',
                        '--gpu-layers','0','--prompt-audio',str(ref),'--prompt-text',r['text'],
                        '--text',text,'--output',str(out)],check=True)
    elif engine in ('f5','espeech'):
        import soundfile as sf
        import torch
        torch.set_num_threads(1)
        options=dict(speed=m.get('speed',1.),nfe_step=m.get('steps',32),cfg_strength=2.)
        if engine=='f5':
            from f5_tts.api import F5TTS
            model=F5TTS(model=m.get('architecture','F5TTS_v1_Base'),ckpt_file=m['weights'],
                        vocab_file=m['vocab'],device=m['device'],vocoder_local_path=m.get('vocoder'))
            y,sr,_=model.infer(ref_file=str(ref),ref_text=r['text'],gen_text=c['marked'],
                               seed=m.get('seed',42),**options)
        else:
            from f5_tts.model import DiT
            from f5_tts.infer.utils_infer import load_model,load_vocoder,infer_process,preprocess_ref_audio_text
            from f5_tts.model.utils import seed_everything
            seed_everything(m.get('seed',42))
            arch=dict(dim=1024,depth=22,heads=16,ff_mult=2,text_dim=512,conv_layers=4)
            model=load_model(DiT,arch,m['weights'],vocab_file=m['vocab'],device=m['device'])
            vocoder=load_vocoder(device=m['device'])
            audio,transcript=preprocess_ref_audio_text(str(ref),r.get('marked',r['text']))
            y,sr,_=infer_process(audio,transcript,c['marked'],model,vocoder,device=m['device'],**options)
        sf.write(out,y,sr)
    else:
        raise ValueError(engine)

def render(folder,channel):
    radio='highpass=f=300:poles=2,lowpass=f=3500:poles=2,acompressor=threshold=0.1:ratio=3:attack=5:release=65'
    if channel=='radio':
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
    if min(voice,raw_voice)<p['voice_min']:issues.append('voice')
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
                score=round(.55*sim+.30*voice+.15*raw_voice,5))

def evaluate(folder,j):
    import torch, soundfile as sf
    torch.set_num_threads(1)
    from faster_whisper import WhisperModel
    from speechbrain.inference.speaker import EncoderClassifier
    import torchaudio
    c,p=j['cue'],j['policy']
    render(folder,c['channel'])
    asr=WhisperModel(p['asr'],device='cpu',compute_type='int8',cpu_threads=1)
    segments,_=asr.transcribe(str(folder/'decoded.wav'),language='ru',condition_on_previous_text=False)
    heard=' '.join(s.text.strip() for s in segments)
    del asr
    speaker=EncoderClassifier.from_hparams(source=p['speaker'],savedir='.cache/speaker')
    def emb(name):
        x,sr=sf.read(folder/name,dtype='float32',always_2d=True)
        mono=torch.from_numpy(x.mean(axis=1)).unsqueeze(0)
        return speaker.encode_batch(torchaudio.functional.resample(mono,sr,16000)).flatten()
    def cosine(a,b):
        v=float(torch.cosine_similarity(emb(a),emb(b),dim=0))
        if not math.isfinite(v):raise ValueError('Invalid voice embedding')
        return v
    raw=cosine('raw.wav','ref.wav')
    voice=cosine('decoded.wav','matched.wav' if c['channel']=='radio' else 'ref.wav')
    flags=None
    if p.get('meter2'):
        base=Path(p['meter2']).resolve()
        os.environ.update(METER2_CTC=str(base/'ctc'),METER2_HEAD=str(base/'head.pt'))
        sys.path.insert(0,str(base))
        import meter2
        x,sr=sf.read(folder/'decoded.wav',dtype='float32')
        measured=meter2.judge(x,sr,c['marked'])
        tokens=re.findall(r'[+а-яё-]+',c['marked'],re.I)
        if len(tokens)!=len(measured):raise ValueError('Stress alignment mismatch')
        flags=[]
        for token,w in zip(tokens,measured):
            if len(re.findall('[аеёиоуыэюя]',token,re.I))<2:continue
            desired=meter2.marked_index(token)
            if desired is None or w.get('best')!=desired or w.get('align',0)<.5:flags.append(token)
    dump(folder/'qa.json',metrics(folder,j,heard,voice,raw,flags))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['synth','qa'])
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    phase,folder=args.phase,args.folder
    job=read(folder/'job.json')
    for f,h in job['hashes'].items():
        if sha(f)!=h:raise ValueError('Changed input '+f)
    {'synth':synth,'qa':evaluate}[phase](folder,job)

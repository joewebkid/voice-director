"""Pinned speech assets. Download only explicitly selected engines."""
import shutil, time, urllib.request
from http.client import HTTPException
from pathlib import Path
from director import sha

MODELS={
 'baseline':('F5 Russian V2','f5','Misha24-10/F5-TTS_RUSSIAN','ea166adeae4c80ec5ee423a671e2bdb83906cf84',
             'F5TTS_v1_Base_v2/model_last_inference.safetensors','f11e788c8d2d86b8d6e3e2e7a12c583932d2494b015b544793c1924360b474d3','F5TTS_v1_Base/vocab.txt'),
 'rl':('ESpeech RL-V2','espeech','ESpeech/ESpeech-TTS-1_RL-V2','f582b6e5897fe8a5835059405a8439d13bdf7684',
       'espeech_tts_rlv2.pt','2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c','vocab.txt'),
 'podcaster':('ESpeech Podcaster','espeech','ESpeech/ESpeech-TTS-1_podcaster','085a53699d939a856224f7b025783c3ae66a2369',
              'espeech_tts_podcaster.pt','4e8129cd532dc4cd3ede35d8421ff6272240a6ec06679f087bd8e7c02d8df835','vocab.txt'),
 'fish':('Fish S2 Pro Q4_K_M','s2','subspecs/s2-pro-gguf','61dd065219c51a8e8e45aa834af7cabb733489d6',
         's2-pro-q4_k_m.gguf','83963e1b7cec980b41eb2163d617e2b6241bfd1564dd880e5b43fc4834807bd9',None),
 'fish-q8':('Fish S2 Pro Q8_0','s2','subspecs/s2-pro-gguf','61dd065219c51a8e8e45aa834af7cabb733489d6',
            's2-pro-q8_0.gguf','e2043182234786e7b975547d3bbcb23ff02e4ff684b82f7fa851287e4cb4f267',None)
}
for variant,size in [('v5_ru',145382211),('v5_6_ru',147664410)]:
    MODELS[variant]=('Silero '+variant+' (stock voices)','silero','https://models.silero.ai/models/tts/ru',variant,variant+'.pt',size,None)

def ranged(url,target,digest):
    from concurrent.futures import ThreadPoolExecutor
    with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':'bytes=0-0'}),timeout=30) as r:
        if r.status!=206:return None
        total=int(r.headers['Content-Range'].split('/')[-1])
    size=8*1024*1024
    chunks=target.with_suffix(target.suffix+'.chunks')
    chunks.mkdir(exist_ok=True)
    def download(start):
        end=min(total,start+size)-1
        path=chunks/str(start)
        if path.exists() and path.stat().st_size==end-start+1:return path
        for attempt in range(7):
            try:
                request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(request,timeout=35) as r:
                    if r.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':raise IOError('Range mismatch')
                    data=r.read()
                if len(data)!=end-start+1:raise IOError('Incomplete chunk')
                path.write_bytes(data)
                return path
            except (OSError, EOFError, HTTPException):
                if attempt==6:raise
                time.sleep(min(10,2**attempt))
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths=list(pool.map(download,range(0,total,size)))
    part=target.with_suffix(target.suffix+'.part')
    with part.open('wb') as out:
        for path in paths:
            with path.open('rb') as src:shutil.copyfileobj(src,out)
    valid=sha(part)==digest
    for path in paths:path.unlink()
    chunks.rmdir()
    if not valid:raise IOError('Weight SHA256 mismatch')
    part.replace(target)
    return str(target)

def fetch(repo,rev,name,folder,digest=None):
    target=folder/name
    if target.is_file() and target.stat().st_size and (not digest or sha(target)==digest):
        return str(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    part=target.with_suffix(target.suffix+'.part')
    url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true'
    print('Fetching',repo,name,flush=True)
    if digest:
        result=ranged(url,target,digest)
        if result:return result
    for attempt in range(4):
        offset=part.stat().st_size if part.exists() else 0
        try:
            request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(request,timeout=90) as response:
                if response.status==206:
                    if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                        raise IOError('Unexpected range')
                else:offset=0
                expected=int(response.headers.get('Content-Length',0))
                with part.open('ab' if offset else 'wb') as out:
                    shutil.copyfileobj(response,out,1024*1024)
                size=part.stat().st_size
                if not size or (expected and size!=expected+offset):raise IOError('Incomplete download')
                if digest and sha(part)!=digest:
                    part.unlink()
                    raise IOError('Weight SHA256 mismatch')
                part.replace(target)
                return str(target)
        except OSError as exc:
            if getattr(exc,'code',None)==416 and part.exists():part.unlink()
            if attempt==3:raise
            time.sleep(2**attempt)

def weights(root,name):
    label,engine,repo,rev,file,digest,vocab=MODELS[name]
    target=root/'models'/name
    if engine=='silero':
        target.mkdir(parents=True,exist_ok=True)
        path=target/file
        if not path.exists():
            tmp=path.with_suffix('.part')
            with urllib.request.urlopen(repo+'/'+file,timeout=90) as r,tmp.open('wb') as out:
                shutil.copyfileobj(r,out,1024*1024)
            if tmp.stat().st_size!=digest:raise IOError('Unexpected Silero package size')
            tmp.replace(path)
        if path.stat().st_size!=digest:raise IOError('Unexpected Silero package size')
        return dict(engine=engine,weights=str(path),revision=rev,repository=repo,sha256=sha(path))
    m=dict(engine=engine,weights=fetch(repo,rev,file,target,digest),revision=rev,repository=repo)
    if engine=='s2':m['tokenizer']=fetch(repo,rev,'tokenizer.json',target)
    if vocab:m.update(vocab=fetch(repo,rev,vocab,target),device='cpu',seed=42)
    return m

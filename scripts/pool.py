"""Serial opt-in queue. Parent owns the voice lock and a Windows CPU job."""
import os, sys, time, subprocess, tempfile, importlib, contextlib
from pathlib import Path
from director import read, dump, key
from runtime_config import identity

def order(cues,names):
    return [(c,n) for n in names for c in sorted(cues,key=lambda x:(x['speaker'],len(x['spoken'])))]

class Pool:
    def __init__(self,cfg):
        self.cfg=cfg
        self.workers={}
        self.options=cfg['optimized']
        self.tmp=tempfile.TemporaryDirectory()
        self.base=Path(self.tmp.name)
        self.guard=None
        if self.options.get('require_guard') and not cfg.get('reuse_directory'):
            raise RuntimeError('Resource supervisor is missing')
        if cfg.get('reuse_directory'):
            sys.path.insert(0,str(Path(cfg['reuse_directory'])/'voice_pipeline'))
            self.guard=importlib.import_module('gof2_resource_limits')
            if not self.guard.enabled() and self.options.get('require_guard'):
                raise RuntimeError('Resource supervisor is disabled')
            if self.guard.enabled():
                policy=read(self.guard.POLICY)
                self.guard.CPU_RATE=int(policy['cpu_percent_hard_cap']*100)
                if not self.guard.ensure_cpu_budget():raise RuntimeError('No CPU guard')
                self.policy=policy
            else:self.guard=None

    def stop(self,phase):
        import psutil
        item=self.workers.pop(phase,None)
        if not item:return
        _,p,log=item
        try:
            if p.poll() is None:
                children=[]
                p.stdin.close()
                # Windows venv launchers can exit before the Torch process releases its log.
                with contextlib.suppress(psutil.NoSuchProcess):
                    children=psutil.Process(p.pid).children(True)
                try:p.wait(30)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(psutil.NoSuchProcess):
                        for child in reversed(psutil.Process(p.pid).children(True)):
                            with contextlib.suppress(psutil.NoSuchProcess):child.kill()
                    p.kill()
                    p.wait()
                if children:psutil.wait_procs(children,timeout=5)
        finally:log.close()

    def close(self):
        for phase in list(self.workers):self.stop(phase)
        for attempt in range(10):
            try:
                self.tmp.cleanup()
                break
            except (PermissionError,NotADirectoryError):
                if attempt==9:raise
                time.sleep(.5)

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    @contextlib.contextmanager
    def lease(self):
        path=self.options.get('gpu_lock')
        if not path:
            if self.cfg.get('reuse_directory'):raise ValueError('Specify shared gpu_lock')
            yield
            return
        import msvcrt,psutil
        if any((proc.info['name'] or '').lower() in ('strata-engine.exe','llama-server.exe') for proc in psutil.process_iter(['name'])):
            raise BlockingIOError('External engine active')
        if any(Path(p).exists() for p in self.options.get('busy_flags',[])):
            raise RuntimeError('External queue busy')
        with open(path,'r+b') as f:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            yield

    def preflight(self,model):
        import psutil
        if psutil.virtual_memory().available<5*2**30:
            for k in list(self.workers):self.stop(k)
            if psutil.virtual_memory().available<5*2**30:raise MemoryError('Low RAM')
        if self.guard:
            sample=self.guard.gpu_sample()
            reason=self.guard.admission(sample,'synthesize')
            if reason:raise BlockingIOError(reason)
            if model.get('device')=='cuda' and sample['gpu_free_mb']<2400:
                raise BlockingIOError('Insufficient GPU reserve')

    def run(self,phase,exe,folder,job,log):
        import psutil
        if phase=='qa' and self.options.get('whisper_cuda'):
            self.stop('synth')
        group=key([exe,identity(phase,job)])
        if phase in self.workers:
            old,process,_=self.workers[phase]
            if old!=group or process.poll() is not None:self.stop(phase)
        if phase=='synth' and (job['model'].get('device')=='cuda' or job['model'].get('layers')) and self.guard:
            if self.guard.gpu_sample()['gpu_free_mb']< (700 if phase in self.workers else 2400):
                self.stop('synth')
                raise RuntimeError('Insufficient GPU reserve')
        if psutil.virtual_memory().available<5*2**30:
            for k in list(self.workers):self.stop(k)
            if psutil.virtual_memory().available<5*2**30:raise RuntimeError('Low RAM')
        if self.guard:
            resident='synth' in self.workers and job['model'].get('device')=='cuda'
            reason=self.guard.admission(self.guard.gpu_sample(),None if resident else ('synthesize' if phase=='synth' else 'verify'))
            if reason:raise RuntimeError(reason)
        t=time.monotonic()
        if phase not in self.workers:
            stream=(self.base/(phase+'.log')).open('wb')
            proc=subprocess.Popen([exe,'-u','-X','utf8',str(Path(__file__).with_name('worker.py')),'serve',phase],
                stdin=subprocess.PIPE,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,VD_IDLE=str(self.options.get('idle',180))))
            self.workers[phase]=(group,proc,stream)
        _,proc,stream=self.workers[phase]
        status=self.base/(phase+'.json')
        status.unlink(missing_ok=True)
        offset=stream.tell()
        paused=[]
        peak=0
        gpu=0
        try:
            import json
            proc.stdin.write((json.dumps([str(folder.resolve()),str(status)])+'\n').encode())
            proc.stdin.flush()
            next_sample=0
            while not status.exists():
                if proc.poll() is not None:raise RuntimeError('Worker exited')
                if time.monotonic()-t>self.cfg.get('timeout_seconds',1800):raise TimeoutError(phase)
                if time.monotonic()>=next_sample:
                    next_sample=time.monotonic()+2
                    root=psutil.Process(proc.pid)
                    rss=0
                    for _,worker,_ in self.workers.values():
                        with contextlib.suppress(psutil.NoSuchProcess):
                            owner=psutil.Process(worker.pid)
                            for x in [owner]+owner.children(True):
                                with contextlib.suppress(psutil.NoSuchProcess):rss+=x.memory_info().rss
                    peak=max(peak,rss)
                    if self.guard:
                        sample=self.guard.gpu_sample()
                        gpu=max(gpu,4096-sample['gpu_free_mb'])
                        temp=sample['gpu_temperature_c']
                        if not paused and temp>=self.guard.GPU_PAUSE:paused=self.guard.pause_tree(root)
                        elif paused and temp<=self.guard.GPU_RESUME:self.guard.resume_tree(paused);paused=[]
                    if psutil.virtual_memory().available<1536*2**20:raise MemoryError()
                    if self.options.get('gpu_lock') and any((proc.info['name'] or '').lower()=='strata-engine.exe' for proc in psutil.process_iter(['name'])):
                        raise BlockingIOError('Strata active')
                time.sleep(.2)
            result=read(status)
            if 'error' in result:raise RuntimeError(result['error'])
            result.update(seconds=time.monotonic()-t,rss=peak,system_gpu_mib=gpu)
            dump(folder/(phase+'-timing.json'),result)
        except BaseException:
            if paused:self.guard.resume_tree(paused)
            self.stop(phase)
            raise
        finally:
            with (self.base/(phase+'.log')).open('rb') as src:
                src.seek(offset)
                log.write(src.read().decode('utf8','replace'))
            if self.guard and phase=='synth':time.sleep(self.policy['tts_cooldown_seconds'])

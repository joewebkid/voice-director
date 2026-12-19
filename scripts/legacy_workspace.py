"""Optional adapter for existing Windows voice_extract workspaces only."""

def configure(cfg, root, reuse, python_in, command):
    pipeline=reuse/'voice_pipeline'
    qa=str(python_in(reuse/'.voice_eval_env'))
    cfg.update(qa_python=qa,accent_python=qa,ffmpeg=str(pipeline/'bin/ffmpeg.exe'),
               lock=str(root/'voice.lock'),accent_options=dict(workdir=str(pipeline/'models/ruaccent')))
    cfg['qa'].update(asr=str(pipeline/'models/whisper-large-v3-turbo-ct2'),
        speaker=str(pipeline/'models/ecapa-voxceleb/embedding_model.ckpt'),
        meter2=None)
    extra=root/'extra'
    cfg['extra_paths']=[str(extra),str(reuse/'.venv/Lib/site-packages')]
    if not (extra/'num2words').is_dir():
        command(qa,'-m','pip','install','--target',extra,'num2words')
    return qa

"""Read the effective Voice Director configuration without starting a worker."""
import argparse
import json
import os
from pathlib import Path
from director import read
from runtime_config import configure, accelerated


def describe(cfg, names=None, home=None):
    cfg = dict(cfg)
    names = names or cfg.get("selected_models", [])
    if not names or len(set(names)) != len(names) or set(names) - set(cfg["models"]):
        raise ValueError("Select distinct installed model IDs")
    runtime = configure(cfg, names, home)
    options = cfg.get("optimized") or {}
    models = {}
    for name in names:
        model = cfg["models"][name]
        if runtime:
            model = accelerated(model, runtime["models"][name])
        engine = model["engine"]
        if engine == "s2":
            layers = model.get("layers", 0)
            models[name] = dict(engine=engine, device="cpu+" + model.get("backend", "cuda") if layers else "cpu",
                                gpu_layers=layers, pipe=bool(options and model.get("pipe")))
        else:
            models[name] = dict(engine=engine, device=model.get("device", "cpu"))
            if engine in ("f5", "espeech"):
                models[name].update(steps=model.get("steps", 32), precision=model.get("precision", "auto"))
    return dict(configuration="machine" if runtime else "project", models=models,
                whisper_requested="cuda/int8_float32" if options.get("whisper_cuda") else "cpu/int8",
                stop_file_present=any(Path(f).exists() for f in options.get("stop_files", [])),
                shared_gpu_lock_configured=bool(options.get("gpu_lock")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?")
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    home = Path(os.environ.get("VOICE_DIRECTOR_HOME", Path.home()/".voice-director"))
    if args.project:
        os.chdir(args.project)
    cfg = read("local.json" if args.project else home/"profile.json")
    print(json.dumps(describe(cfg, args.models, home), ensure_ascii=False, indent=2))

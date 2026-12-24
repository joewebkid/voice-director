# Serial workers and local deployment

The normal director.py run command reads runtime.json from VOICE_DIRECTOR_HOME
(default ~/.voice-director). The file is optional and machine-local. With
enabled set to true, a matching lock, engine, weights and revision for every
requested model activate the deployment. It does not rewrite project settings.
F5 and ESpeech use CUDA FP32. Fish requires a compatible VD_PIPE binary and
SHA-256 digests of the executable and its DLLs. A stock CLI cannot use this
protocol. The checked-in scripts do not install or download a custom executable.

Use the environment variable VOICE_DIRECTOR_LEGACY=1 to bypass the machine
configuration. Explicit project settings take priority, including optimized
set to false. Existing verified legacy takes with the same inputs are reused.
Increment the cue revision for a new performance. A positive cue speed overrides
the F5 or ESpeech model speed for that cue. Use 0.5 only for a brief phrase
whose end gets cut off, then review the result.

QA keeps CPU INT8 Whisper and ECAPA in one worker across speakers and engines
while its policy and QA files are unchanged. Reference embeddings are keyed
by actual audio content. Each stage checks its own inputs. The parent records
hashes for both stages. A change to a QA asset starts a new QA worker.
A single unmarked Russian ё supplies the stress position in a simple word.
Explicit stress marks take priority. Alignment and acoustic scores still apply.

## Explicit project configuration

Add an `optimized` object to the project's local.json with
`threads` (1, 2, 4 or 6), `idle` (seconds) and an absolute `gpu_lock` path.
The Windows GPU lock uses a nonblocking one-byte lock at offset zero.
Optional `stop_files` and `busy_flags` are lists of paths. A stop file
prevents starting the next take. A busy flag rejects a stage.
Managed projects use the existing resource supervisor in their reuse directory.
The controller requires psutil and filelock.

Run the usual plan and run commands with this checkout's scripts/director.py.
Only one stage runs at a time. CPU models can stay loaded between cues.
GPU models are released before releasing the GPU lock. A dead worker is
replaced on the next job. Inspect failed takes and change the revision before
retrying. Store the generated .voice-cache outside version control.
Per-stage timing files contain wall times, sampled process-tree RSS and
system-wide GPU memory for the 4 GiB test device. These are sampled estimates.

The optional pipe flag requires a compatible local build of the Fish CLI.
Standard binaries must leave this flag disabled.

## CUDA handoff

For a CUDA-enabled VD_PIPE build, set a positive layers count in the local
Fish runtime entry. The codec stays on CPU. The tested SM 6.1 host used 8
layers. Set options.fish_cuda_bin to the local CUDA DLL directory.
With options.whisper_cuda enabled, the supervisor closes synthesis before
running Whisper in a separate CUDA INT8/FP32 process. options.cuda_bin can
point to a directory with compatible cuDNN and cuBLAS libraries. The child
exits before CPU scoring. A CUDA ASR error triggers CPU INT8 transcription
and is recorded in qa-timing.json. A successful GPU pass writes asr-cuda.json.

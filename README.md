# Voice Director

[Русский](README.ru.md) · [Codex skill](SKILL.md)

Run one local speech model or compare any number of selected models on the same Russian dialogue. Keep the delivery text, spoken version, stress marks and acting directions separate. Inspect the final MP3, record editorial decisions and compare results by speaker and channel.

The documentation is bilingual. The pronunciation and recognition workflow targets Russian.

## Shared installer

[Choose one installation method](https://github.com/joewebkid/codex-skills). Git, Codex CLI, Node.js 22.16+.

```sh
npx github:joewebkid/codex-skills install voice-director --en
npx github:joewebkid/codex-skills setup voice-director --en
```

Local speech production. Run `setup voice-director` with Python and select models before downloading. For a quick test choose v5_ru and set the pilot entry in scene.json to `{"silero_voice":"baya"}`.

## Install with a model picker

Start with Git and Python with venv and pip. Run the following in PowerShell. Enter one number or a comma-separated list of options. You decide the count and names. Empty input cancels installation.

```powershell
git clone https://github.com/joewebkid/voice-director.git "$HOME/.codex/skills/voice-director"
$skill = "$HOME/.codex/skills/voice-director"
$project = "$HOME/voice-work/demo"
py "$skill/install.py" --project $project
```

The standard Codex installer copies files without running hooks. On first invocation, $voice-director asks for the selection and runs install.py. When started from another checkout, install.py also copies the skill. On Linux and macOS use python3 and ~/.codex/skills/voice-director.

Setup obtains Python 3.11 through uv when invoked outside Python 3.10/3.11. It creates isolated environments, locates or installs FFmpeg, prepares RUAccent and num2words, fetches Whisper and ECAPA, then downloads selected speech weights and vocabularies. F5 and ESpeech share Vocos. Fish builds s2.cpp with CMake and downloads the tokenizer and GGUF. Provide a C++17 compiler such as Visual Studio Build Tools with C++ support for Fish. Setup leaves system compilers and drivers alone. Allow several GB of disk and internet access. Repeat the command to resume large downloads.

Settings live in ~/.voice-director/profile.json. Override the directory with VOICE_DIRECTOR_HOME. Reinstall with the entire desired selection. Downloads are retained. The installer backs up an existing project local.json before updating it. Use --reuse with a trusted compatible Windows voice_extract directory to reuse F5, Vocos, environments, speech recognition, FFmpeg and Meter2.

```powershell
py "$skill/install.py" --list
py "$skill/install.py" --models rl --dry-run
py "$skill/install.py" --project $project --models baseline rl fish
py "$skill/install.py" --check
```

The third command installs three models without the menu. Use just rl or any combination you choose. Use --add --models fish to extend a saved selection. Pass --project again to refresh an existing project. The saved selection becomes the run default. Restart Codex after installation.

## Prepare a scene

Edit scene.json and local.json. Replace the sample pilot.wav and transcript together. Use a clean single voice and a complete phrase (0.7–11.5 seconds accepted, 3–9 preferred). Use different speaker keys for distinct performances. Give each line a stable id, revision, speaker, channel (station or radio) and caption. Use target for the intended asset path, parent_take for a revision and before/after for neighbouring dialogue. Add the actual editor to operator.

- spoken expands quantities, dates, units and abbreviations. Supported automatic cases include “в 2026 году” and “20 000 кредитов”. Supply explicit spoken for other cases, including inflected amounts. Always check grammar.
- marked fixes pronunciation. A plus precedes the stressed vowel. “Сколько ст+оит?” and “Он сто+ит” illustrate two readings. With --accent RUAccent sees adjacent turns for lines without marked. The sample has explicit marks. Remove marked to test predictions. Inspect plan.json, then correct scene.json and plan again.
- directed contains the same words with optional bracketed acting cues for S2. Never insert these into subtitles. F5 uses marked. Confirm the stress convention of each checkpoint.

## Available options

| ID | Model |
|---|---|
| baseline | [F5 Russian V2](https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN) |
| rl | [ESpeech RL-V2](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2) |
| podcaster | [ESpeech Podcaster](https://huggingface.co/ESpeech/ESpeech-TTS-1_podcaster) |
| fish / fish-q8 | [S2 Pro Q4_K_M or Q8_0](https://huggingface.co/subspecs/s2-pro-gguf) · [s2.cpp](https://github.com/rodrigomatta/s2.cpp) |
| v5_ru / v5_6_ru | [Silero Russian](https://github.com/snakers4/silero-models) |

For Silero set silero_voice in the speaker entry in scene.json to aidar, baya, kseniya, xenia or eugene. It reads spoken using a stock voice. The fields audio and text are optional for a Silero-only project. Voice similarity is unavailable, so compare Silero previews separately from cloned voices. v5_6_ru also supports questions, emphasis and exclamations. Check each model’s terms. No weights are bundled.

## Compare and decide

```powershell
py "$skill/scripts/director.py" plan $project --accent
py "$skill/scripts/director.py" run $project
py "$skill/scripts/director.py" report $project
py "$skill/scripts/director.py" feedback $project --take TAKE_HASH --by Editor --note "Rushed ending"
py "$skill/scripts/director.py" pick $project --take TAKE_HASH --by Editor --note "Checked stress and ending"
```

Pass --models rl or a list of IDs to run a subset. Use the full take hash from report.json. The runner is serial, with a lock, cooldown and timeout. Set lock to the shared lock path on a managed machine. Separate projects otherwise have separate locks. One thread is not a CPU hard cap. Use an external supervisor when thermal or CPU limits are required. The runner does not control hardware temperature or install an APK.

Audio checks use independent faster-whisper text, normalized character similarity, a reference suffix match, the final word, ECAPA voice embeddings on raw and matched-channel audio, duration, level, pitch span, pace and radio bandwidth. Radio uses a simple bandpass and compressor. A tail match flags a take for review without cutting audio. Set qa.meter2 to a trusted local folder with meter2.py, ctc/ and head.pt plus its dependencies for acoustic stress checking. Without it stress remains unverified. Pitch span alone cannot certify a question. Listen for character drift, emphasis and clipped syllables.

Scores weight text 55%, delivered voice 30% and raw voice 15%. Only candidates with no blocking issues are suggested. Warnings, close scores and single survivors require listening. Scores are heuristics. The editor records the final decision. Confirm warnings before using pick.

## Audit trail

- takes/HASH holds job.json, reference, raw WAV, MP3, decoded audio, logs and QA. Each engine starts separately. Inspect failed logs before incrementing revision. A completed identical job is reused.
- events.jsonl records inputs, hashes, operator, execution, evaluations, picks and feedback. Keep project files private. Back up this folder with the audio.
- report.json compares current candidates and counts evaluated, passed and picked per voice and model. Compare equal sets of lines. This is a decision history, not a trained selector.
- delivery.json lists current selections with caption, duration, destination and checksum. Replan and rebuild the report after changes. Keep old takes for comparison. No automatic release.

## Check settings without synthesis

Run `python -B -X utf8 scripts/status.py` in the skill folder. Append the project path and optionally `--models rl fish` to resolve project settings. For actual devices and fallback inspect the take logs. See [worker configuration](OPTIMIZED.md) for CUDA handoff, hybrid Fish and short-line retries.

## Verification

Install requirements-test.txt and run `python -m unittest discover -s tests`. These tests do not run neural inference. A validated local deployment does not establish compatibility on a fresh machine.

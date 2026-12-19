# Voice Director

[Русский](README.ru.md) · [Codex skill](SKILL.md)

Compare 2–4 locally configured speech models on the same Russian dialogue. Keep the delivery text, spoken version, stress marks and acting directions separate. Inspect the final MP3, record editorial decisions and compare results by speaker and channel.

The documentation is bilingual. The pronunciation and recognition workflow targets Russian.

## Install

Use Python 3.10 or 3.11 and FFmpeg with libmp3lame on PATH (or set FFMPEG to its executable). Clone into your user skills directory and restart Codex. The following PowerShell example uses a private working folder outside the repository. On Linux and macOS use ~/.codex/skills, python3.11 and .envs/NAME/bin/python.

```powershell
git clone https://github.com/joewebkid/voice-director.git "$HOME/.codex/skills/voice-director"
$skill = "$HOME/.codex/skills/voice-director/scripts"
$project = "$HOME/voice-work/demo"
py -3.10 "$skill/director.py" init $project
py -3.10 "$skill/setup_voice.py" $project --install accent qa f5
```

Setup creates isolated environments in the project, checks imports and saves installed versions. It needs network access and several GB. The first model loads may also download RUAccent, vocoder, speaker and ASR assets. If you already have environments, set qa_python and the individual model python paths in local.json. Run planning with the accent environment. Hardware-specific Torch/CUDA builds may need separate installation.

## Prepare a scene

Edit scene.json and local.json. Replace the sample pilot.wav and transcript together. Use a clean single voice and a complete phrase (0.7–11.5 seconds accepted, 3–9 preferred). Use different speaker keys for distinct performances. Give each line a stable id, revision, speaker, channel (station or radio) and caption. Use target for the intended asset path, parent_take for a revision and before/after for neighbouring dialogue. Add the actual editor to operator.

- spoken expands quantities, dates, units and abbreviations. Supported automatic cases include “в 2026 году” and “20 000 кредитов”. Supply explicit spoken for other cases, including inflected amounts. Always check grammar.
- marked fixes pronunciation. A plus precedes the stressed vowel. “Сколько ст+оит?” and “Он сто+ит” illustrate two readings. With --accent RUAccent sees adjacent turns for lines without marked. The sample has explicit marks. Remove marked to test predictions. Inspect plan.json, then correct scene.json and plan again.
- directed contains the same words with optional bracketed acting cues for S2. Never insert these into subtitles. F5 uses marked. Confirm the stress convention of each checkpoint.

## Configure engines

Keep only the models you intend to use in local.json. Paths are relative to the project. Provide trusted files and confirm their terms before use.

| Engine | Local inputs |
|---|---|
| [F5](https://github.com/SWivid/F5-TTS) | Compatible Russian weights and vocabulary, optional architecture and local vocoder |
| [ESpeech RL-V2](https://huggingface.co/ESpeech/ESpeech-TTS-1_RL-V2) | DiT checkpoint and matching vocabulary. Optional setup_voice.py PROJECT --fetch-rl after installing f5 |
| [S2 Pro via s2.cpp](https://github.com/rodrigomatta/s2.cpp) | Build or install the CLI separately and provide the binary and compatible GGUF. CPU mode, one thread |

Other checkpoints can use separate IDs if compatible. The optional fourth slot does not imply support for Drama 3. No weights or recordings are distributed.

## Compare and decide

```powershell
py -3.10 "$skill/setup_voice.py" $project --check
& "$project/.envs/accent/Scripts/python.exe" "$skill/director.py" plan $project --accent
& "$project/.envs/qa/Scripts/python.exe" "$skill/director.py" run $project --models baseline rl
py -3.10 "$skill/director.py" report $project
py -3.10 "$skill/director.py" feedback $project --take TAKE_HASH --by Editor --note "Rushed ending"
py -3.10 "$skill/director.py" pick $project --take TAKE_HASH --by Editor --note "Checked stress and ending"
```

Use the full take hash from report.json. The runner is serial, with a lock, cooldown and timeout. Set lock to the shared lock path on a managed machine. Separate projects otherwise have separate locks. One thread is not a CPU hard cap. Use an external supervisor when thermal or CPU limits are required. The runner does not control hardware temperature or install an APK.

Audio checks use independent faster-whisper text, normalized character similarity, a reference suffix match, the final word, ECAPA voice embeddings on raw and matched-channel audio, duration, level, pitch span, pace and radio bandwidth. Radio uses a simple bandpass and compressor. A tail match flags a take for review without cutting audio. Set qa.meter2 to a trusted local folder with meter2.py, ctc/ and head.pt plus its dependencies for acoustic stress checking. Without it stress remains unverified. Pitch span alone cannot certify a question. Listen for character drift, emphasis and clipped syllables.

Scores weight text 55%, delivered voice 30% and raw voice 15%. Only candidates with no blocking issues are suggested. Warnings, close scores and single survivors require listening. Scores are heuristics. The editor records the final decision. Confirm warnings before using pick.

## Audit trail

- takes/HASH holds job.json, reference, raw WAV, MP3, decoded audio, logs and QA. Each engine starts separately. Inspect failed logs before incrementing revision. A completed identical job is reused.
- events.jsonl records inputs, hashes, operator, execution, evaluations, picks and feedback. Keep project files private. Back up this folder with the audio.
- report.json compares current candidates and counts evaluated, passed and picked per voice and model. Compare equal sets of lines. This is a decision history, not a trained selector.
- delivery.json lists current selections with caption, duration, destination and checksum. Replan and rebuild the report after changes. Keep old takes for comparison. No automatic release.

## Verification

Run python -m unittest discover -s tests with num2words installed. Tests use synthetic metadata, not neural inference. Validate the full stack on one short authorized line before scaling up. Fresh GPU installs and end-to-end inference across all engines have not been verified here.

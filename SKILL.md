---
name: voice-director
description: Prepare Russian dialogue dubbing, install and run user-selected local TTS models, review voice, stress, radio and timing, and track takes. Use for dialogue localization, переозвучка, озвучка реплик and model benchmarks. Excludes music and unrelated audio editing.
---

# Voice Director

Read [English](README.md) or [Русский](README.ru.md) for deployment, commands, thresholds and limitations. Use absolute script paths and a private project outside this skill. Run Python in UTF-8 mode.

## Installation and model choice

For installation, first use, or a request to change models, look for profile.json under VOICE_DIRECTOR_HOME or ~/.voice-director. If absent or changing, run python install.py --list. Present available names in the user's language. Ask which ones to install together if unspecified, allowing ONE, several or all. The count is the size of their selection. If they already named models, use those. For an addition keep existing choices. Never assume every engine or download an unselected voice. For an existing managed workspace check local assets before installing.

Use the skill's absolute install.py path with --models followed by their IDs and --project followed by the private project path. Complete setup including runtime, shared QA, FFmpeg, weights, vocabulary/tokenizer and any chosen native backend. On Windows use --reuse only for a verified compatible voice_extract workspace. Verify the resulting profile, report actual installed IDs and distinguish installation from synthesis. If the standard Codex installer only copied files, perform this setup on first invocation. Do not silently run a test generation. For subsequent runs use the saved selection or an explicit subset, and allow changes. For Silero ask for the stock voice and treat it as a preview without identity matching.

## Before a production run

- Use the installed scripts. Run `python -B -X utf8 <skill>/scripts/status.py <project>` with absolute paths and the same optional `--models` subset planned for `run`. Omit the project to inspect the profile. This reads settings and checks registered Fish binary hashes. It does not reserve the GPU or test inference. Check live resources, queues and stop files separately.
- Follow the resolved selection. On the validated Pascal installation, F5 and ESpeech use CUDA FP32, Fish uses 8 CUDA layers with the remaining layers and codec on CPU, and Whisper uses CUDA INT8/FP32 after synthesis exits. Other machines and explicit project settings can differ. Preserve project steps, seed, voice and thresholds. See [worker configuration](OPTIMIZED.md).
- Check Strata activity, queued requests, GPU memory and the shared GPU lock. Low GPU utilization alone does not establish availability. Never interrupt active work, delete locks or resume a paused queue. Only unload an idle competing model with authorization, through its normal API after rechecking busy and queued status. Respect the current supervisor limits and cooling pauses.
- For production requests use the requested material directly. Keep separate benchmark queues stopped unless requested. Never initiate parameter sweeps, extra variants or automatic publishing as part of routine QA.

## Directing and reviewing Russian dialogue

- For Russian Fish dialogue prefer a clean approved Russian reference by the same speaker when available. Preserve any reference the user chose. An English reference can carry an accent despite a high similarity score. Compare ECAPA scores against the same reference and channel. When testing a different reference, identify the change and evaluate accent by ear.
- For F5 and ESpeech listen to the last syllable of very brief lines even when Whisper matches every word. Check leading silence and the available speech duration. If the end is cut off and a retry is authorized, change the cue revision and set `"speed": 0.5` on that cue only. Keep the same seed and reference, replan and listen again. This recovered a missing word in a two-word line on the tested voice. Do not apply it to a whole scene or to Fish.
- Use explicit stress marks when known. A single ё in a simple word supplies the target when no explicit mark is present. If a historical flag may reflect missing markup, check alignment and the measured vowel separately. Keep the original result. For questions check the intended emphasis and ending by ear. A transcript, pitch statistic or score cannot establish the performance.
- Keep an edited preview separate from the source take. Check breaths, phrase boundaries, timing and the tail after edits. QA of the source does not certify the edited file.

## Verify the actual run

Check the process exit, events, result hashes, QA issues and warnings. For accelerated runs inspect `synth-timing.json`, `qa-timing.json` and `run.log`. Confirm hybrid Fish from both weight buffers and the reported GPU layer count. Confirm Whisper from `asr_device` and `asr-cuda.json`. Report CPU fallback and any CUDA error. Check `fish_profile_hit` and `fish_reused` separately. GPU workers exit before CUDA QA, so cached reference codes do not imply a resident model. Distinguish synthesis, ASR, full QA, cooldown and total elapsed time. Compare like-for-like inputs and label single-run observations.

## Production

1. Inspect the project's working queue, source IDs, review history, current parent, caps and available hardware. Preserve approved takes. On an existing managed pipeline use its lock, thermal watchdog and resource supervisor. The standalone runner does not provide hard caps. Never launch competing heavy jobs.
2. Resolve speaker, setting, emotion, previous/next turn, intended pacing and key words. Write one stable ID per cue. Keep captions verbatim. Expand dates, amounts, units, abbreviations and names in spoken according to grammar. Compare two plausible meanings of homographs against the surrounding turns. Use marked for authoritative pronunciation and directed only for acting tags. If meaning remains uncertain, keep the line in review. Recheck the plan before synthesis.
3. Choose a clean approved reference per speaker. Verify transcript against the actual audio, exclude other speakers, clipped endings, music and long silence. Prefer complete 3–9 second phrases. When cropping, use speech boundaries and update transcript and hash together. Keep the same reference across models. Never feed an already filtered reference through a second radio stage.
4. Use only engines the user explicitly chose for the comparison. If unspecified, prepare a shortlist and the plan. Run one model or any number of distinct configurations chosen by the user, one at a time, retaining seeds and versions. Do not silently substitute a provider, switch to cloud, upload samples, restart a paused queue or deploy to a device.
5. Inspect report.json, raw and final audio. Verify stress on named words, independent transcript, identity and drift at both ends, pacing, exact question nucleus, breaths, tails, radio and absence of English carryover. A short-word ASR mismatch needs direct evidence. Preserve the rejection. Never rewrite a failing score to accept it. If a clip needs correction, keep its parent take ID, change the revision, and render only affected cues in a separate project or subset. Stop at the agreed budget.
6. Rank passing takes per cue and compare by speaker and channel. Use report suggestions to focus listening on ties, mismatches and unverified checks. Record actual selections and reasons using pick. Record a rejected suggestion or later correction with feedback. Revisit recurring issues using history across revisions. Compare rates on the same scenes before changing defaults. Do not infer human approval from model scores.
7. Verify delivery hashes against current captions and revisions. Hand off only the requested reviewed delta. Keep models, voices, logs, project files and private paths outside public source control. Summarize selected, disputed, failed and untested items separately.

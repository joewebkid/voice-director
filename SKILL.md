---
name: voice-director
description: Prepare Russian dialogue dubbing, install and run user-selected local TTS models, review voice, stress, radio and timing, and track takes. Use for dialogue localization, переозвучка, озвучка реплик and model benchmarks. Excludes music and unrelated audio editing.
---

# Voice Director

Read [English](README.md) or [Русский](README.ru.md) for deployment, commands, thresholds and limitations. Use absolute script paths and a private project outside this skill. Run Python in UTF-8 mode.

## Installation and model choice

For installation, first use, or a request to change models, look for profile.json under VOICE_DIRECTOR_HOME or ~/.voice-director. If absent or changing, run python install.py --list. Present available names in the user's language. Ask which ones to install together if unspecified, allowing ONE, several or all. The count is the size of their selection. If they already named models, use those. For an addition keep existing choices. Never assume every engine or download an unselected voice. For an existing managed workspace check local assets before installing.

Use the skill's absolute install.py path with --models followed by their IDs and --project followed by the private project path. Complete setup including runtime, shared QA, FFmpeg, weights, vocabulary/tokenizer and any chosen native backend. On Windows use --reuse only for a verified compatible voice_extract workspace. Verify the resulting profile, report actual installed IDs and distinguish installation from synthesis. If the standard Codex installer only copied files, perform this setup on first invocation. Do not silently run a test generation. For subsequent runs use the saved selection or an explicit subset, and allow changes. For Silero ask for the stock voice and treat it as a preview without identity matching.

## Local deployment

Use the installed director.py run command for configured workers. Check the
machine-local runtime.json and the project selection before estimating device
use. Keep the chosen voices, revisions, seed, steps and QA thresholds. See
[worker configuration](OPTIMIZED.md). If a very short F5 or ESpeech take
loses its ending, use a separate revision with cue speed 0.5 when a retry is
authorized. Do not slow an entire scene. Preserve the previous result.

## Production

1. Inspect the project's working queue, source IDs, review history, current parent, caps and available hardware. Preserve approved takes. On an existing managed pipeline use its lock, thermal watchdog and resource supervisor. The standalone runner does not provide hard caps. Never launch competing heavy jobs.
2. Resolve speaker, setting, emotion, previous/next turn, intended pacing and key words. Write one stable ID per cue. Keep captions verbatim. Expand dates, amounts, units, abbreviations and names in spoken according to grammar. Compare two plausible meanings of homographs against the surrounding turns. Use marked for authoritative pronunciation and directed only for acting tags. If meaning remains uncertain, keep the line in review. Recheck the plan before synthesis.
3. Choose a clean approved reference per speaker. Verify transcript against the actual audio, exclude other speakers, clipped endings, music and long silence. Prefer complete 3–9 second phrases. When cropping, use speech boundaries and update transcript and hash together. Keep the same reference across models. Never feed an already filtered reference through a second radio stage.
4. Use only engines the user explicitly chose for the comparison. If unspecified, prepare a shortlist and the plan. Run one model or any number of distinct configurations chosen by the user, one at a time, retaining seeds and versions. Do not silently substitute a provider, switch to cloud, upload samples, restart a paused queue or deploy to a device.
5. Inspect report.json, raw and final audio. Verify stress on named words, independent transcript, identity and drift at both ends, pacing, exact question nucleus, breaths, tails, radio and absence of English carryover. A short-word ASR mismatch needs direct evidence. Preserve the rejection. Never rewrite a failing score to accept it. If a clip needs correction, keep its parent take ID, change the revision, and render only affected cues in a separate project or subset. Stop at the agreed budget.
6. Rank passing takes per cue and compare by speaker and channel. Use report suggestions to focus listening on ties, mismatches and unverified checks. Record actual selections and reasons using pick. Record a rejected suggestion or later correction with feedback. Revisit recurring issues using history across revisions. Compare rates on the same scenes before changing defaults. Do not infer human approval from model scores.
7. Verify delivery hashes against current captions and revisions. Hand off only the requested reviewed delta. Keep models, voices, logs, project files and private paths outside public source control. Summarize selected, disputed, failed and untested items separately.

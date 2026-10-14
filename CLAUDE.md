# CLAUDE.md — rules for Claude Code

AI-driven DJ mixing system (solo university project). Two owned house/EDM tracks are
separated into 4 stems with Demucs, analyzed (beats, downbeats, key, structure, energy,
vocal activity), and rendered into a ~1 minute WAV excerpt from a JSON transition plan.
An LLM will write the plans later. **Current phase: week 1 environment spike. Do not build the LLM part.**

## Safety
- Work only inside this project folder.
- `data/tracks/` is READ-ONLY. Never modify, move, rename or delete files there.
- Never delete files anywhere without asking me first.
- Never publish, upload or push anything without asking me.
- API keys live only in environment variables. Never write a real key in any file. Never commit `.env`.

## Workflow
- Do one small task at a time.
- Show me a plan before writing code.
- Tell me how to test each change.
- Record every version problem and workaround in `notes/SPIKE_NOTES.md`.
- At the end of every stage (each prompt/task), add a new stage to `PROJECT_LOG.txt`, in the same
  simple style: short, plain sentences covering what I asked, what was done, my own changes and
  decisions, problems and fixes, mini tests (WORKED / FAILED), and the result (commit or not).
  Also update its "WHERE THINGS STAND NOW" section.

## Code
- Each pipeline stage is its own module with JSON in and JSON out, so it can be re-run or replaced alone.
- Cache heavy results (decoded WAV, stems, features). Never recompute if the cached file exists, unless I pass `--force`.
- Prefer simple, readable code over clever code. I am a student and must explain every part.

## Audio input
- Original files in `data/tracks/` (MP3, M4A, ...) are converted once with `scripts/convert_to_wav.py`
  to 44.1 kHz stereo WAV in `data/tracks_wav/` (uses ffmpeg).
- Beat This, Demucs and the renderer only read the converted WAV files, never the original MP3 or M4A.
  `get_beats()` raises an error for anything that is not `.wav`.

## Dependencies
- Do not change the torch version. torch 2.14.1 and torchaudio 2.11.0 are mismatched on purpose;
  do not change either without re-running `scripts/check_env.py` and the Demucs test.
- enum34 stays uninstalled (msaf lists it, but does not need it on Python 3.11).

## Analysis backends
- Beat and downbeat tracking: **Beat This** (`beat-this`, default), then **librosa** as fallback.
  Set in `src/djmix/config.py` (`BEAT_BACKEND`). Other code only calls `djmix.analyze.beats.get_beats()`.
- Beat This always runs with `dbn=False` (the DBN option needs madmom).
- Do not use or install madmom or the Visual Studio C++ build tools.
- Never switch to the librosa fallback without telling me.

## Project constraints
- 4/4 house/EDM, 120–128 BPM.
- Tempo gap between the two tracks is at most 6%.
- Only the incoming track is time-stretched, by one constant ratio.
- Output peak at or below -1 dBFS.

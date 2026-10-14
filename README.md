# AI DJ Mixing

Solo university project: an AI-driven DJ mixing system with LLM-based transition planning.

## Pipeline
1. **Input:** two owned house/EDM tracks (`data/tracks/`, listed in `data/tracks.csv`).
2. **Separate:** Demucs splits each track into 4 stems (vocals, drums, bass, other).
3. **Analyze:** beats, downbeats, key, structure, energy and vocal activity, saved as JSON.
4. **Plan:** an LLM writes a JSON transition plan *(later; not built yet)*.
5. **Render:** a deterministic renderer turns the plan and stems into a ~1 minute WAV excerpt.

Each stage is its own module with JSON in and JSON out.

## Status
Week 1: environment spike. See `notes/SPIKE_NOTES.md` for versions, problems and workarounds.

## Setup

Tested on **Windows 11, Python 3.11, CPU only**. All commands run from the project folder.

### 1. Install the system programs (once per computer)

| Program | Why | How (Windows) |
|---|---|---|
| Python 3.11 | the pinned versions were tested on 3.11 only (msaf needs old numpy/scipy) | [python.org](https://www.python.org/downloads/) 3.11.x installer, **or** `uv python install 3.11` if you use [uv](https://docs.astral.sh/uv/) |
| ffmpeg | convert other formats (e.g. M4A) to WAV; librosa decoding fallback | `winget install Gyan.FFmpeg` or `choco install ffmpeg` |
| git | clone the repo | `winget install Git.Git` |

Not needed:
- **No C++ compiler / Visual Studio Build Tools.** Beat tracking uses Beat This, not madmom.
- **No Rubber Band program.** Time stretching uses `pedalboard.time_stretch`.

### 2. Create the virtual environment

With the Python launcher (python.org install):
```
py -3.11 -m venv .venv
```
Or with uv:
```
uv venv --python 3.11 --seed .venv
```

Activate it (PowerShell):
```
.venv\Scripts\Activate.ps1
```
(macOS/Linux: `source .venv/bin/activate`)

### 3. Install the Python libraries
```
python -m pip install -r requirements.txt
python -m pip uninstall -y enum34
```
This installs exact pinned versions. torch comes from PyTorch's CPU index (set inside `requirements.txt`).
The second line removes `enum34`, an old backport that msaf lists but does not need on Python 3.11.
After that, `pip check` reports `msaf 0.1.80 requires enum34, which is not installed`; this is expected.

### 4. Check the environment (also downloads the beat model once)
```
python scripts/check_env.py
```
Every row should say PASS, ending with `RESULT: PASS`. Two WARNs are expected and fine:
`torch pair` (torch 2.14.1 with torchaudio 2.11.0 is a deliberate mismatch) and `rubberband` (not needed).

The first run needs **internet**: it downloads the Beat This model `final0` (about 78 MB) to
`%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt`. After that it works offline.
If beat tracking is too slow on your CPU, set `BEAT_THIS_CHECKPOINT = "small0"` (about 8 MB)
in `src/djmix/config.py`.

### 5. Run the tests
```
python -m pytest
```

### 6. Convert your tracks to WAV
Put owned tracks in `data/tracks/` (MP3, M4A, FLAC, OGG or WAV), then:
```
python scripts/convert_to_wav.py
```
This writes 44.1 kHz stereo WAVs to `data/tracks_wav/` with ffmpeg and skips files already converted.

**Rule:** Beat This, Demucs and the renderer only read the converted WAVs in `data/tracks_wav/`,
never the original MP3 or M4A. The beat wrapper raises an error if you give it anything else.
(soundfile can read MP3 and Beat This would fall back to it, but M4A does not load at all, so
converting everything once keeps every stage on the same input.)

### 7. Try beat tracking on one track
```
python scripts/spike_beats.py data/tracks_wav/my_track.wav
```
It prints beats, downbeats and BPM, and writes a click-track overlay to `outputs/checks/`
(loud click = downbeat, quiet click = other beat). Results are cached in `data/cache/features/`;
add `--force` to recompute, or `--backend librosa` to try the fallback.

### 8. Beat tracking QA (optional)
```
python scripts/beat_qa.py --force
python scripts/msaf_qa.py
```
Runs both beat backends on every track in `data/tracks.csv`, applies automatic checks
(`qa_beats`), and writes `outputs/qa/beat_qa.csv`, `outputs/qa/msaf_qa.csv`,
`outputs/qa/listen_timestamps.txt` and click files in `outputs/checks/`.
Automatic checks cannot confirm the downbeat is on the real "1": listen to the click files.

### Not on Windows?
Only Windows has been tested. On macOS, change the torch lines in `requirements.txt`
from `torch==2.14.1+cpu` / `torchaudio==2.11.0+cpu` to `torch==2.14.1` / `torchaudio==2.11.0`.

## Layout
- `src/djmix/`: library code (one module per stage)
- `scripts/`: command-line entry points (`check_env.py` checks the setup)
- `data/tracks/`: your owned music (read-only, not in git)
- `data/tracks_wav/`: converted 44.1 kHz stereo WAVs, the pipeline's input (not in git)
- `data/cache/`: stems and features (not in git)
- `plans/handwritten/`: hand-written plans for testing the renderer
- `outputs/mixes/`: rendered mixes; `outputs/checks/`: click-track overlays; `outputs/qa/`: QA tables
- `notes/SPIKE_NOTES.md`: versions, problems and workarounds
- `rules.yaml`: transition rules (draft)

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
```
This installs exact pinned versions. torch comes from PyTorch's CPU index (set inside `requirements.txt`).

### 4. Check the environment (also downloads the beat model once)
```
python scripts/check_env.py
```
Every row should say PASS (a WARN for `rubberband` is expected and fine), ending with `RESULT: PASS`.

The first run needs **internet**: it downloads the Beat This model `final0` (about 78 MB) to
`%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt`. After that it works offline.
If beat tracking is too slow on your CPU, set `BEAT_THIS_CHECKPOINT = "small0"` (about 8 MB)
in `src/djmix/config.py`.

### 5. Run the tests
```
python -m pytest
```

### 6. Try beat tracking on one track
Put an owned track in `data/tracks/` (WAV or MP3), then:
```
python scripts/spike_beats.py data/tracks/my_track.mp3
```
It prints beats, downbeats and BPM, and writes a click-track overlay to `outputs/checks/`
(loud click = downbeat, quiet click = other beat). Results are cached in `data/cache/features/`;
add `--force` to recompute, or `--backend librosa` to try the fallback.

**Audio formats:** WAV and MP3 work directly. Other formats (e.g. M4A) do not load in Beat This;
convert them first: `ffmpeg -i track.m4a track.wav`.

### Not on Windows?
Only Windows has been tested. On macOS, change the torch lines in `requirements.txt`
from `torch==2.14.1+cpu` / `torchaudio==2.11.0+cpu` to `torch==2.14.1` / `torchaudio==2.11.0`.

## Layout
- `src/djmix/`: library code (one module per stage)
- `scripts/`: command-line entry points (`check_env.py` checks the setup)
- `data/tracks/`: your owned music (read-only, not in git)
- `data/cache/`: decoded WAVs, stems and features (not in git)
- `plans/handwritten/`: hand-written plans for testing the renderer
- `outputs/mixes/`: rendered mixes; `outputs/checks/`: click-track overlays
- `notes/SPIKE_NOTES.md`: versions, problems and workarounds
- `rules.yaml`: transition rules (draft)

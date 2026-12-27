# AI DJ Mixing

Solo university project: an AI-driven DJ mixing system with LLM-based transition planning.
There is a house version (`rules.yaml`) and a provisional drum and bass version (`rules_dnb.yaml`).

## Pipeline
1. **Input:** two owned tracks in `data/tracks/`, listed in `data/tracks.csv` (house) or
   `data/dnb_tracks.csv` (drum and bass).
2. **Separate:** Demucs splits each track into 4 stems (vocals, drums, bass, other).
3. **Analyze:** beats, downbeats, key, structure, energy and vocal activity, saved as JSON.
4. **Plan:** a rule-based baseline planner and an LLM each write a JSON transition plan.
5. **Render:** a deterministic renderer turns the plan and stems into a ~1 minute WAV excerpt.

Each stage is its own module with JSON in and JSON out.

## Status
**Prototype v0 is complete.** It was built in this order:

| Step | Stage | State |
|---|---|---|
| — | environment, beats, downbeats, tempo | **built** |
| 1 | separation (`separate.py`, `separate_all.py`) | **built** |
| 2 | tempo fit + rule-based baseline planner (`tempo.py`, `plan.py`, `planners/baseline.py`) | **built** |
| 3 | renderer + alignment check (`render.py`, `render_plan.py`, `render_naive.py`) | **built** |
| 4 | key, energy, vocal/bass activity, structure, feature summary | **built**; key verified against published keys (2 of 3 correct, `scripts/check_keys.py`) |
| 5 | `rules.yaml` + validator (`validate.py`) | **built** |
| 6 | LLM planner (last) | **built** (3 pairs planned, all valid first time) |
| D&B | separate drum and bass version (`src/djmix/dnb/`), baseline and LLM planner | **built**, rules provisional |
| App | local mix player (`src/djmix/webapp/`, `webapp/`) | **built** (no uploads or listening test) |

Every unbuilt stage raises `NotImplementedError` rather than returning a fake result.
`PROGRESS_SUMMARY.md` has the milestone status, the measured findings and the open questions.
msaf has been dropped (`outputs/qa/msaf_qa.csv`: no clear improvement over chance).
Structure is reported two ways: fixed 16-bar blocks as the fallback, plus boundaries
detected from per-bar energy and bass changes and snapped to the 8-bar grid. See `notes/SPIKE_NOTES.md` for versions, problems and
workarounds, and `PROJECT_LOG.txt` for the stage-by-stage history.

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

### 9. Mix two drum and bass songs
In the browser: run `python scripts/run_app.py`, drop two songs on the page and press "Mix them".
It finds the beat and the drops by itself. Tick "Let me check the beat first" to check them by ear.
Dropped songs are copied to `data/uploads/` (not in git). They are only mixed with each other.
"Make the LLM version too (paid)" is ticked: then every mix also asks OpenAI for a plan, for at most
$0.35 per pair. Untick it to make only the free naive and baseline mixes.

Or with one command:
```
python scripts/mix_two.py "data/tracks/Song A.mp3" "data/tracks/Song B.mp3"
```
Song A plays out and song B comes in. The command converts both songs, adds new ones to
`data/dnb_tracks.csv`, analyzes them, makes the baseline and naive mixes and opens the player.
IDs from the list work too: `python scripts/mix_two.py dnb1 dnb4`.

It stops once for each new song so you can listen to it with clicks (high = beat 1, low = other
beats, long beep = a new 16-bar phrase). Press Enter if it is right, or type the time of a drop,
like `1:05.3`, to move the phrases. `--yes` skips this. Songs without one steady tempo of 170 to
178 BPM are refused. When the beat tracker gets lost, the drum hits are checked instead
(`src/djmix/dnb/drum_grid.py`), and if the tempo changes only the steady part is used. If only the other order can be mixed, it says so. It never overwrites a mix
and never calls the LLM.

### 10. Mix player (drum and bass)
```
python scripts/run_app.py
```
Opens http://127.0.0.1:8010. "New mix" takes two songs (see 9). "Previous mixes" lists every saved
pair with one row per version (naive, baseline, LLM), to open in the player or download as WAV.
Needs Node.js 22 the first time, to build the page. The first load of a pair takes about half a
minute while the tracks are analyzed; after that the result is cached in `data/cache/webapp/`.

It shows both waveforms on one timeline, or the volume curve of every stem (key S), plus the LLM's
saved reasons, the baseline's fixed rules, the validator's warnings and a small comparison. It never
changes a saved plan or mix.

"Make LLM version" is a PAID button for pairs without an LLM mix. It shows the highest price and
calls OpenAI only after the click (up to 4 tries). It is only needed when "Mix them" made none. Song names and measured numbers are sent, never
audio. It needs `OPENAI_API_KEY` in `.env`. Every call is logged in `outputs/qa/dnb/llm_calls.jsonl`.

The pairs come from the files in `plans/dnb_*` and `outputs/mixes/dnb/`. Missing naive mixes are
made with `python scripts/render_dnb_naive.py`.

If the automatic phrases of a D&B song are wrong, write a time in seconds where a 16-bar phrase
starts in the `phrase_start_s` column of `data/dnb_tracks.csv`, like setting the beat grid by hand
in DJ software. Then make its mixes with `scripts/make_dnb_mix.py --pair ...`.

The D&B baseline (`src/djmix/dnb/rolling.py`) is based on the "rolling transition" of Vande Veire
& De Bie (2018), see `notes/REFERENCES.md`. It replaced the first, hand-written baseline, whose
plans and mixes (`..._dnb_baseline`, `..._dnb_naive`) are kept but not shown in the player.

When an expert has confirmed a track's beat 1,
write `yes` in its `beat1_confirmed` column in `data/dnb_tracks.csv`.

### Not on Windows?
Only Windows has been tested. On macOS, change the torch lines in `requirements.txt`
from `torch==2.14.1+cpu` / `torchaudio==2.11.0+cpu` to `torch==2.14.1` / `torchaudio==2.11.0`.

## Layout
- `src/djmix/`: library code (one module per stage).
  Built: `config.py`, `analyze/beats.py`, `clicks.py`.
  Also built: `audio_io.py`, `separate.py`, `render.py`, `tempo.py`, `plan.py`,
  `validate.py`, `planners/baseline.py`, `analyze/{structure,key,energy}.py`.
- `scripts/`: command-line entry points. Built: `check_env.py`, `convert_to_wav.py`,
  `spike_beats.py`, `beat_qa.py`, `msaf_qa.py` (kept as evidence; msaf is dropped).
  Also built: `separate_all.py`, `make_plan.py`, `render_plan.py`, `render_naive.py`,
  `make_features.py`. Still a stub that raises `NotImplementedError`:
  `spike_one_track.py` (not part of v0).
- `data/tracks/`: your owned music (read-only, not in git)
- `data/tracks_wav/`: converted 44.1 kHz stereo WAVs, the pipeline's input (not in git)
- `data/cache/`: stems and features (not in git)
- `plans/handwritten/`: hand-written plans for testing the renderer
- `outputs/mixes/`: rendered mixes; `outputs/checks/`: click-track overlays; `outputs/qa/`: QA tables
- `notes/SPIKE_NOTES.md`: versions, problems and workarounds
- `notes/REFERENCES.md`: papers behind the DJ rules and the D&B baseline
- `rules.yaml`: transition rules — **the single source of truth**, read by `config.py`,
  the baseline planner and the validator
- `outputs/features/`: bar-indexed JSON feature summaries; `outputs/qa/alignment.csv`: beat drift per pair
- `src/djmix/dnb/`: the drum and bass version. Scripts: `make_dnb_mix.py`, `plan_dnb_llm.py`,
  `render_dnb_naive.py`
- `src/djmix/webapp/` and `webapp/`: the mix player's server and page. Page tests: `npm test` in `webapp/`
- `tests/`: `test_beats.py`, `test_separate.py`, `test_tempo.py`, `test_plan.py`,
  `test_baseline.py`, `test_render.py`, `test_analyze.py`, `test_validate.py`, `test_llm.py`,
  `test_dnb.py`, `test_dnb_rolling.py`, `test_dnb_llm.py`, `test_dnb_naive.py`, `test_webapp.py` — all passing, none skipped

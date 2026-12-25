# Spike notes (week 1: environment spike)

## Environment

### Machine
- OS: Windows 11 Home 10.0.26200, 64-bit
- CPU: AMD Ryzen 5 5625U (6 cores / 12 threads), 15 GB RAM
- GPU: AMD Radeon integrated only. No CUDA (no NVIDIA), no MPS (Apple only).
  PyTorch has no support for this GPU on Windows.
- **torch device: `cpu`**
- Demucs speed on CPU: 5 s of audio took 7.0 s (about 1.4x real time).
  Expect roughly 6–9 minutes per 6-minute track. Stems are cached, so this is paid once.
- Beat This speed on CPU: 32 s of audio took 3.2 s (about 10x faster than real time), `final0` model.

### Python
- **Python 3.11.13**, installed with `uv python install 3.11` (user folder, no admin).
- Virtual environment: `.venv` (created with `uv venv --python 3.11 --seed .venv`).
- Why 3.11:
  - 3.12 removed `distutils` and `imp`, which older packages' build scripts rely on.
  - 3.10 reaches end of life in October 2026.
  - torch, demucs, librosa, pedalboard all ship Windows wheels for 3.11.
- Python 3.12 and 3.13 are also installed on this machine but are not used.

### System programs
| Program | Status | Notes |
|---|---|---|
| ffmpeg | installed (8.0, Chocolatey) | converts other formats (e.g. M4A) to WAV; librosa fallback decoder. **Not used by Beat This** (see problem 9) |
| rubberband | **not installed, not needed** | no winget/choco package; replaced by `pedalboard.time_stretch` (problem 4) |
| Microsoft C++ Build Tools | **not installed, not needed** | was only needed for madmom, which was dropped (problem 6) |

### Pinned versions (direct dependencies)
Full list of all 84 packages (enum34 removed, problem 11): `requirements.txt`.

| Library | Version | Import test | Notes |
|---|---|---|---|
| numpy | 1.26.4 | PASS | deliberately < 2 (problem 1) |
| scipy | 1.11.4 | PASS | deliberately old (problem 3) |
| soundfile | 0.14.0 | PASS | libsndfile 1.2.2 (reads WAV and MP3) |
| librosa | 0.11.0 | PASS | 1.0 not possible (problem 2) |
| torch | 2.14.1+cpu | PASS | from https://download.pytorch.org/whl/cpu |
| torchaudio | 2.11.0+cpu | PASS | newest available; works with torch 2.14.1 (problem 7) |
| demucs | 4.1.0 | PASS | `htdemucs` loads; separation smoke test passed |
| beat-this | 1.1.0 | PASS | replaces madmom (problem 6); model `final0` |
| rotary-embedding-torch | 0.9.1 | PASS | dependency of beat-this |
| einops | 0.8.2 | PASS | dependency of beat-this and demucs (was already installed) |
| soxr | 1.1.0 | PASS | dependency of beat-this and librosa (was already installed) |
| tqdm | 4.70.1 | PASS | dependency of beat-this and demucs (was already installed) |
| msaf | 0.1.80 | PASS | segmentation test on synthetic audio passed (`sf`, `foote`) |
| pedalboard | 0.9.26 | PASS | `time_stretch` gives exact expected length |
| pyyaml | 6.0.3 | PASS | |
| pytest | 9.1.1 | PASS | |
| madmom | — | not used | dropped (problem 6) |
| pyrubberband | — | not used | dropped (problem 4) |

### Problems hit and fixes

**1. numpy version choice (precaution, not a failure).**
madmom (2018) and msaf (2023) were written before numpy 2.
Chose numpy 1.26.4 (last 1.x) up front so every later install builds against it.
torch 2.14.1, librosa 0.11.0 and beat-this 1.1.0 all work with it.

**2. librosa 1.0.0 cannot be installed on Python 3.11.**
librosa 1.0.0 requires Python >= 3.12 and numpy >= 2.1.
pip automatically chose librosa 0.11.0, the newest that fits. Pinned 0.11.0.

**3. msaf 0.1.80 fails to import: `ImportError: cannot import name 'inf' from 'scipy'`.**
Cause: `msaf/pymf/sivm_search.py` does `from scipy import inf`; newer scipy (1.17.1 was installed)
no longer re-exports numpy names.
- Fix attempt 1: install from GitHub (`pip install git+https://github.com/urinieto/msaf.git`).
  **Failed**: pip could not fetch a git submodule of the repo.
- Fix attempt 2: downgrade to `scipy==1.11.4`. **Worked.** `pip check` reports no conflicts,
  and `msaf.process()` ran end to end on a 60 s synthetic file.
- Side note: msaf pulls in `enum34`, an old backport that can break Python's `enum`.
  Checked: Python still uses its built-in `enum` (`enum.IntFlag` present), so it is harmless here.

**4. rubberband command-line tool not available.**
No winget or Chocolatey package exists for it.
**Decision:** do not install pyrubberband. Use `pedalboard.time_stretch` instead
(pedalboard contains the Rubber Band library, so no external program is needed).
Tested: stretching 4.000 s by 128/124 gave 3.875 s, exactly as expected.

**5. Demucs prints "You are sending unauthenticated requests to the HF Hub".**
Harmless. The model weights download from Hugging Face without an account.
Setting an `HF_TOKEN` environment variable would only raise rate limits. Not needed.

**6. madmom dropped; replaced by Beat This.**
Why madmom was dropped (checked in the v0.16.1 source on GitHub, not installed):
- The PyPI release 0.16.1 (2018) is **source only** with Cython C extensions. On Windows it needs
  the Microsoft Visual Studio C++ build tools, which are not installed and will not be installed.
- It does **not support Python 3.10+**: `madmom/processors.py` line 23 does
  `from collections import MutableSequence` (removed in Python 3.10), and `setup.py` uses
  `distutils` (removed in Python 3.12).
- It does **not support newer numpy**: it uses the `np.float` / `np.int` aliases, removed in numpy 1.24.

**Decision:** use **Beat This** (`beat-this` 1.1.0, https://github.com/CPJKU/beat_this) for beats and
downbeats. Pure Python wheel, no compiler. Always run with `dbn=False` (the DBN option needs madmom).
Fallback order: Beat This, then librosa (`librosa.beat.beat_track` + downbeats from kick/bass energy).
Both are behind one wrapper: `djmix.analyze.beats.get_beats()`.

**7. torchaudio was not installed, and its newest version is older than torch.**
Demucs 4.1.0 reads audio with `sphn`, so it never installed torchaudio. beat-this requires it.
Newest torchaudio is 2.11.0, but torch is 2.14.1. A dry run showed pip would install
`torchaudio==2.11.0+cpu` **without changing torch**. Installed it; import and
`torchaudio.functional.resample` work with torch 2.14.1. No fix needed.

> **torchaudio and torch versions are mismatched on purpose; do not change without re-running
> the check_env and the Demucs test.** Demucs 4.1 does not need torchaudio at all (it reads audio
> with `sphn`). Beat This only needs it for its optional loading path (`torchaudio.load`, which
> fails here anyway, see problem 9). `scripts/check_env.py` shows this pair as a WARN, not a FAIL.

**8. Beat This model download.**
First use downloads `final0` (77.3 MB) from `cloud.cp.jku.at` to
`%USERPROFILE%\.cache\torch\hub\checkpoints\beat_this-final0.ckpt` (took about 7 s).
`scripts/check_env.py` checks for this file and downloads it if missing. `small0` (~8 MB) is the
fallback if CPU speed becomes a problem (`BEAT_THIS_CHECKPOINT` in `src/djmix/config.py`).

**9. `torchaudio.load` does not work (needs TorchCodec); Beat This still reads WAV and MP3.**
torchaudio 2.11 hands file loading to a separate package, `torchcodec`, which is not installed:
`ImportError: TorchCodec is required for load_with_torchcodec`.
Beat This's `load_audio` tries torchaudio first, then **falls back to soundfile**, which reads
WAV and MP3 itself (libsndfile 1.2.2). So **ffmpeg is not used for MP3** in this setup.
Tested: WAV and MP3 load fine; **M4A fails**. Workaround: convert first with
`ffmpeg -i track.m4a track.wav`. Not installing torchcodec (it would also need ffmpeg's shared
libraries; the Chocolatey ffmpeg is a static "essentials" build).

**Decision (week 1 fixes):** the pipeline only reads converted WAVs. `scripts/convert_to_wav.py`
uses ffmpeg to turn every MP3/M4A/FLAC/OGG/WAV in `data/tracks/` into 44.1 kHz stereo WAV in
`data/tracks_wav/`. Beat This, Demucs and the renderer read only those. `get_beats()` raises a
clear error for any other extension. ffmpeg's role: **conversion**, not MP3 decoding for Beat This.
`check_env.py` checks separately that soundfile reads a 1-second MP3 and that ffmpeg exists.

**10. Beat This on a synthetic test pattern: double tempo. (Plumbing smoke test only, not accuracy evidence.)**
On a generated 124 BPM pattern (sine kick on each beat, noise hi-hat between beats, chord on beat 1),
Beat This returned beats every 0.240 s = **250 BPM** (double time: it counted the hi-hats), and
downbeats every 2 beats. librosa got 123.05 BPM but placed beats on the hi-hats (off-beat phase).
This pattern is far from real music, which Beat This was trained on, so this is **not** taken
as a failure. **Plumbing smoke test only, not accuracy evidence.** The real check is the
"Beat tracking QA" section below, on owned tracks.

**11. enum34 removed; `pip check` now reports msaf's stale requirement.**
Before (2026-10-15): `pip show enum34` → enum34 1.1.10, required by msaf. It installs a top-level
`enum/` package into site-packages. Python's own `enum` was still used (the standard library comes
first on the import path), but it is a hidden trap, so it was removed:
`pip uninstall -y enum34`.
After: `import msaf` → `0.1.80` works, and `enum` comes from the standard library.
`pip check` output after removal:
```
msaf 0.1.80 requires enum34, which is not installed.
```
This is a metadata-only complaint: msaf lists enum34 unconditionally but does not need it on
Python 3.11. Accepted. Note that `pip install -r requirements.txt` re-installs enum34 (as a
dependency of msaf), so the README says to run `python -m pip uninstall -y enum34` afterwards.
**numpy in use: 1.26.4** (tightest limit: scipy 1.11.4 needs numpy < 1.28; librosa, msaf,
beat-this, numba, pandas and scikit-learn all accept 1.26.4).

**12. Beat cache key used only the file name.**
The old cache file was `features/<track_id>/beats_<method>.json`: replacing a file with different
audio under the same name would have returned stale beats. New name:
`beats_<backend>_<model>_v<wrapper version>_<sha1 of WAV bytes, 12 chars>.json`.
A test checks that changing backend, model, wrapper version or file content changes the path.

**13. Windows text encoding.** Python on Windows writes text as cp1252 unless told otherwise; a
script editing this file crashed on "→" and left it empty (restored from git). Always pass
`encoding="utf-8"` when reading/writing text files, or set `PYTHONUTF8=1`.

**14. msaf writes files next to its input.** It assumes a dataset layout and wrote
`data/estimations/<name>.jams` (one level above `data/tracks_wav/`), plus a features file in the
current folder. Fix: `scripts/msaf_qa.py` runs msaf on a copy of the WAV inside a temporary folder.
`data/estimations/` is also in `.gitignore`. The 3 old `.jams` files are still on disk (not deleted).

## Beat tracking: synthetic smoke test

### Synthetic pattern: plumbing smoke test only, not accuracy evidence
This only shows that install, model download, file loading, caching and click output work.
It says nothing about accuracy on real music. Beat This was first run on a generated file
(32 s, 124 BPM, first beat at 0.500 s, WAV and MP3 give identical results):

| Item | Beat This (`final0`, cpu) | librosa fallback |
|---|---|---|
| beats / downbeats | 124 / 58 | 64 / 16 |
| first 8 beats (s) | 0.5, 1.0, 1.24, 1.48, 1.72, 1.96, 2.2, 2.44 | 0.766, 1.254, 1.741, 2.206, 2.694, 3.181, 3.669, 4.156 |
| first 4 downbeats (s) | 0.5, 1.24, 1.72, 2.2 | 0.766, 2.694, 4.644, 6.571 |
| last beat vs duration | 31.24 s vs 31.97 s → seconds ✔ | 31.25 s vs 31.97 s → seconds ✔ |
| median interval → BPM | 0.2400 s → 250.00 BPM ✘ (double) | 0.4876 s → 123.05 BPM ✔ |
| inference time | 3.2 s (7.9 s incl. model load) | 8.6 s |

Real-music results: see "Beat tracking QA" below.

## Beat tracking QA (real tracks)

> **Automatic checks only, listening check pending.** Nothing here proves a downbeat is on the
> real "1" of the bar; only listening to the click files can confirm that.

Run on 2026-10-15 with `scripts/convert_to_wav.py`, `scripts/beat_qa.py --force` and
`scripts/msaf_qa.py`. Tables: `outputs/qa/beat_qa.csv`, `outputs/qa/msaf_qa.csv`
(details: `outputs/qa/beat_qa_details.json`; timestamps: `outputs/qa/listen_timestamps.txt`).

| track | file | length | bpm_guess | notes |
|---|---|---|---|---|
| t01 | Calvin Harris - Feel So Close (Extended Mix) | 4:06 | 128 | vocals |
| t02 | deadmau5 - Fifths (Original Mix) | 6:19 | 128 | instrumental |
| t03 | deadmau5 - Strobe (Club Edit) | 6:21 | 128 | long breakdown |

### Results
| track | backend | model | bpm_from_beats | bpm_from_bars | vs guess | 4-beat bars | bar CV | half/double | verdict | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| t01 | beat_this | final0 | 127.66 | 127.66 | -0.27% | 97.4% | 0.231 | no | PASS | 18.9 |
| t01 | librosa | beat_track | 128.40 | 128.40 | +0.31% | 100% | 0.023 | no | PASS | 5.1 |
| t02 | beat_this | final0 | 127.66 | 127.66 | -0.27% | 99.0% | 0.036 | no | PASS | 21.6 |
| t02 | librosa | beat_track | 128.40 | 128.40 | +0.31% | 100% | 0.015 | no | PASS | 2.0 |
| t03 | beat_this | final0 | 128.34 | 255.32 | +0.27% | 34.7% | 0.542 | no | REVIEW | 20.6 |
| t03 | beat_this | final1 | 128.34 | 255.32 | +0.27% | 31.0% | 0.573 | no | REVIEW | 20.2 |
| t03 | beat_this | final2 | 128.34 | 255.32 | +0.27% | 37.6% | 0.600 | no | REVIEW | 20.9 |
| t03 | librosa | beat_track | 128.40 | 128.40 | +0.31% | 100% | 0.008 | no | PASS | 2.0 |

Seconds include loading the model (Beat This) and, for the first librosa run, numba compilation.
The tempo resolution is about ±0.35 BPM (times are on a 20 ms / 23 ms grid), which is why
several tracks show exactly the same value. All three tracks are ~128 BPM, as guessed.

### Findings
1. **Tempo: both backends are right on all 3 tracks** (within 0.35% of 128), no half/double errors.
2. **QA bug found and fixed:** the specified formula `60 / median(single beat interval)` read
   every track as 130.43 BPM (Beat This) / 129.20 (librosa), because times are stored on a
   20 ms / 23 ms grid (128 BPM = 23.4 frames per beat, rounded to 23). That made t01 and t02
   fail the 2% beats-vs-bars check purely from rounding. `qa_beats` now measures tempo over
   8 beats (`tempo_bpm`), and a unit test with 20 ms rounding guards this.
3. **t03 (Strobe): Beat This downbeats fail outside the main groove, with every model.**
   From ~150 s to ~320 s the downbeats are a perfect 4-beat grid. In the intro (0-150 s,
   ambient/arpeggio, weak kick) and outro (320-381 s) it marks a "downbeat" every 1-2 beats.
   final1 and final2 fail the same way (31-38% four-beat bars), so changing the model does not help.
   This matters: intros and outros are exactly where a DJ mixes in and out.
4. **librosa's PASS on bar checks is automatic, not evidence.** Its downbeats are defined as
   every 4th beat, so "4-beat bars" and "beats vs bars agree" can never fail. QA cannot tell
   whether librosa chose the right beat as "1". Only listening can.
5. t01 has a high bar CV (0.23) despite PASS: a couple of very long "bars" (gaps with no
   detected downbeats, e.g. the intro before the first downbeat at 0:20.9). Not a verdict criterion.

### Which model was best
Beat This **final0** = final1 = final2 on tempo; on t03 downbeats none is clearly better
(final2 37.6% > final0 34.7% > final1 31.0% four-beat bars, all far below 95%). No reason to
change from final0.

### Recommendation (pending the listening check)
- **Keep Beat This final0 as the default for beats.**
- **Do not trust raw Beat This downbeats in intros/outros/breakdowns.** Proposed for week 2
  (not built): since house is constant tempo, take Beat This's beat times, find the bar phase
  from the steady main section (where downbeats form a clean 4-beat grid), and extend that
  constant 4-beat grid over the whole track. Then re-run `qa_beats`.
- Keep librosa only as a fallback: its tempo is fine, but its bar phase is a guess.

### msaf vs fixed 16-bar blocks
Bar grid: first Beat This downbeat + multiples of 16 bars, bar length from the beat tempo
(not from Beat This downbeats, which are broken in t03's intro). A boundary counts as "on grid"
within ±1 bar. Chance level: 3 in 16 = **18.75%**. Fixed 16-bar blocks are on the grid by
definition, so msaf only adds value if it is clearly above chance.

| track | algorithm | boundaries | on 16-bar grid | fraction | chance | runtime |
|---|---|---|---|---|---|---|
| t01 | sf | 8 | 0 | 0% | 19% | 57 s |
| t01 | foote | 11 | 0 | 0% | 19% | 43 s |
| t02 | sf | 10 | 2 | 20% | 19% | 68 s |
| t02 | foote | 9 | 2 | 22% | 19% | 67 s |
| t03 | sf | 10 | 2 | 20% | 19% | 69 s |
| t03 | foote | 12 | 1 | 8% | 19% | 70 s |

- msaf did **not crash** (with scipy 1.11.4).
- **msaf boundaries are at chance level.** It adds nothing over fixed 16-bar blocks as measured.
- Caveat: on t01 most boundaries sit ~3.5-4 bars past a 16-bar line (consistent offset), which
  suggests the first Beat This downbeat (0:20.9) is not a phrase start. Even with the best of all
  16 possible offsets (an optimistic upper bound), msaf reaches only 22-50% on grid, and its
  boundaries are often 1-3 bars off, too coarse for bar-accurate cut points.
- **Recommendation: drop msaf.** Use fixed 16-bar blocks, plus per-bar kick/bass energy to find
  breakdowns (it found t01's intro 0:21-1:27 and t03's breakdown 1:16-2:26; for t02 it found
  only 3 quiet bars at the very end). Dropping msaf would also remove the scipy 1.11.4 pin and
  the enum34 problem. Decision is yours; msaf is still installed.

## What worked
- uv-installed Python 3.11 + venv.
- Demucs `htdemucs` separation on CPU.
- msaf segmentation (with scipy 1.11.4).
- pedalboard time stretching.
- Beat This install (no compiler), model download, inference on CPU (WAV input; MP3 also loads via soundfile).
- Beat wrapper with JSON cache and click-track overlay (peak exactly -1.00 dBFS).
- WAV conversion with ffmpeg; Beat This tempo on 3 real tracks (all within 0.35% of 128 BPM).

## What broke
- See "Problems hit and fixes" above.

## Exam Q3 notebook (Kaggle, Gemini) — 2026-12-15
- Kaggle runs **Python 3.10**; the project is 3.11. The copied code in `exam/q3_agent.ipynb`
  avoids 3.11-only features. It was tested offline in a separate **uv Python 3.10 venv** in the
  session scratchpad (not the project `.venv`, so no project pins were touched).
- `google-genai==2.33.0`: `%pip install` prints "you may need to restart the kernel". Not needed:
  `google.genai` is imported for the first time in the next cell.
- Gemini 3 models: no `temperature=0` (they are meant to run at the default). Thought parts must
  be skipped when joining the answer text, and the model's turn must be sent back unchanged so
  its thought signatures are kept.
- `check_plan` takes its changes as a JSON **string**: a Gemini function schema needs fixed
  property names, and plan paths are free-form.
- Found while building it: `validate()` reports a 12-bar plan through `check_plan_shape`
  (length line), so `_check_length` is never reached for it. The notebook tags that line as
  `allowed_lengths_bars`.
- Not tested yet: a live call to `gemini-3.5-flash-lite` (no key used here).
- Eval section (part e): the critic call uses `response_mime_type="application/json"` with no
  tools (supported). The agent call keeps a JSON-only instruction, because JSON mode combined
  with function calling was not tested on this model.
- Found while building it: one rule can produce two messages (I5 gives two `stem_span`
  messages), so rule ids are compared de-duplicated / as a set.
- Kaggle run, 2026-12-15 (versions 1 and 2, pushed with `kaggle kernels push`, CLI 2.2.5):
  - The Kaggle image is **Python 3.13.18**, not 3.10 as assumed. The notebook ran fine on it.
  - Version 2 was pushed AFTER the GOOGLE_API_KEY secret was switched on, but
    `UserSecretsClient().get_secret()` raised **ConnectionError**, so the run fell back to the
    mock. Likely cause (not confirmed): user secrets are not attached to versions started
    through the API; they work in runs started from the Kaggle editor (Save Version ->
    Save & Run All).
  - The CLI login is in `~/.kaggle/access_token` / `credentials.json` (newer auth), not
    `kaggle.json`. Neither file was opened; the username came from `kaggle config view`.
- Editor run on Kaggle (secret worked, [LIVE]): every call failed with
  `RuntimeError: Cannot send a request, as the client has been closed.`
  Cause (reproduced offline): in google-genai 2.33.0 `genai.Client` has a `__del__` that closes
  its HTTP client. The notebook's `RetryingClient` kept only `client.models`, so the `Client`
  was garbage-collected at once and closed the connection under it. Fix: keep a reference to
  the `Client` itself. The mock tests missed it because the mock has no connection to close.
  FIXED (stage 21): `RetryingClient` now keeps `self.client`. Regression test
  `control_real_client_stays_open_inside_wrapper` builds a real `genai.Client` (dummy key, no
  request), forces `gc.collect()`, and checks the connection is still open; it fails on the
  old wrapper. Grading now prints "RUN INVALID" when any case has an API error.
- First live run with a free-tier key (stage 24): 5 cases got 429 "You exceeded your current
  quota" after ~17 back-to-back calls; a call ~25 s later worked (per-minute limit). Workaround
  (stage 25): MIN_CALL_INTERVAL_S = 4.5 between ANY two model calls, agent and critic. The full
  429 text and the retry decision are now kept in the trace (e6), to see which quota it was.

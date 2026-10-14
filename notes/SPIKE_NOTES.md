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
Full list of all 85 packages: `requirements.txt`.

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

**10. Beat This on a synthetic test pattern: double tempo.**
On a generated 124 BPM pattern (sine kick on each beat, noise hi-hat between beats, chord on beat 1),
Beat This returned beats every 0.240 s = **250 BPM** (double time: it counted the hi-hats), and
downbeats every 2 beats. librosa got 123.05 BPM but placed beats on the hi-hats (off-beat phase).
This pattern is far from real music, which Beat This was trained on, so this is **not** taken
as a failure. The real check is step 4 below, on an owned track.

## Beat tracking result (step 4)

### Synthetic pattern (no owned track available yet)
`data/tracks/` is empty, so Beat This was first tested on a generated file
(32 s, 124 BPM, first beat at 0.500 s, WAV and MP3 give identical results):

| Item | Beat This (`final0`, cpu) | librosa fallback |
|---|---|---|
| beats / downbeats | 124 / 58 | 64 / 16 |
| first 8 beats (s) | 0.5, 1.0, 1.24, 1.48, 1.72, 1.96, 2.2, 2.44 | 0.766, 1.254, 1.741, 2.206, 2.694, 3.181, 3.669, 4.156 |
| first 4 downbeats (s) | 0.5, 1.24, 1.72, 2.2 | 0.766, 2.694, 4.644, 6.571 |
| last beat vs duration | 31.24 s vs 31.97 s → seconds ✔ | 31.25 s vs 31.97 s → seconds ✔ |
| median interval → BPM | 0.2400 s → 250.00 BPM ✘ (double) | 0.4876 s → 123.05 BPM ✔ |
| inference time | 3.2 s (7.9 s incl. model load) | 8.6 s |

### Owned track
**TODO:** add one owned track to `data/tracks/` and its `bpm_guess` to `data/tracks.csv`, then run
`python scripts/spike_beats.py data/tracks/<file>` and record the output here.

## What worked
- uv-installed Python 3.11 + venv.
- Demucs `htdemucs` separation on CPU.
- msaf segmentation (with scipy 1.11.4).
- pedalboard time stretching.
- Beat This install (no compiler), model download, inference on CPU, WAV and MP3 input.
- Beat wrapper with JSON cache and click-track overlay (peak exactly -1.00 dBFS).

## What broke
- See "Problems hit and fixes" above.

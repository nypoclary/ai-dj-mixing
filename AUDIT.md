# AUDIT — AI-Driven DJ Mixing System with LLM-Based Transition Planning

Read-only audit. Date: 12 November 2026. Repo: `C:\Users\clari\Desktop\AI_DJ_Mixing`, branch `main`, HEAD `3719f2a`.
Nothing was edited or installed. This file is the only file created. The test suite and
`check_env.py` were run once with your approval (results in §5); no other code was executed.

## Headline

The project is exactly where its own `PROJECT_LOG.txt` says it is: **end of the week 1 environment
spike**. The environment is pinned and verified, and one analysis stage (beats and downbeats) is
genuinely finished, tested and QA'd on three real tracks.

Everything downstream of beat tracking is a **one-line docstring stub**: `separate.py`, `audio_io.py`,
`render.py`, `analyze/structure.py`, `scripts/separate_all.py`, `scripts/render_plan.py`,
`scripts/spike_one_track.py`, `tests/test_render.py`. `rules.yaml` is a draft with every value
commented out (`version: 0`, `status: draft`).

There is **no crude end-to-end run**: `outputs/mixes/` and `plans/handwritten/` contain only
`.gitkeep`, and `data/cache/stems/` is empty, so Demucs has never been run on the real tracks.

This is not a criticism of pace — `CLAUDE.md` explicitly says *"Current phase: week 1 environment
spike. Do not build the LLM part."* The audit measures the code against the full milestone list you
gave, so most of milestones 2–4 reads NOT STARTED by design.

### A note on scope

This audit was initially pointed at `C:\Users\clari\Desktop\Capstone_code`, which is a different
project (the "Reminiscence Music Recommender" — a dementia reminiscence-therapy recommender with
AHP/FAISS/knowledge-graph pipelines). It contains no audio, DJ or mixing code of any kind. The two
projects are unrelated; nothing from this audit applies to that repo.

---

## 1. Codebase map

### Entry points

All scripts are run from the project root with the venv active. All add `src/` to `sys.path`
themselves, so the package does not need installing.

| Script | Lines | Status | What it does |
|---|---|---|---|
| `scripts/check_env.py` | 191 | working | Imports every required library, prints a PASS/FAIL/WARN/SKIP table, checks ffmpeg/rubberband on PATH, exits 1 on any FAIL. |
| `scripts/convert_to_wav.py` | 71 | working | ffmpeg: mp3/m4a/flac/ogg/wav → 44.1 kHz stereo 16-bit WAV into `data/tracks_wav/`. Skips existing unless `--force`. |
| `scripts/spike_beats.py` | 78 | working | Beat tracking on one track; prints stats, writes a click overlay. `--backend`, `--force`. |
| `scripts/beat_qa.py` | 170 | working | Runs both beat backends over every track in `tracks.csv`, applies `qa_beats`, escalates to final1/final2 on REVIEW, writes `beat_qa.csv`, `beat_qa_details.json`, `listen_timestamps.txt` and click files. |
| `scripts/msaf_qa.py` | 125 | working | Runs msaf `sf` and `foote`, measures how many boundaries land on a 16-bar grid vs. chance (3/16). Writes `msaf_qa.csv`. |
| `scripts/separate_all.py` | 1 | **STUB** | Docstring only. |
| `scripts/render_plan.py` | 1 | **STUB** | Docstring only. |
| `scripts/spike_one_track.py` | 1 | **STUB** | Docstring only. |

### Library — `src/djmix/`

| File | Lines | Status | What it does |
|---|---|---|---|
| `config.py` | 25 | working | Paths, `SAMPLE_RATE=44100`, `CHANNELS=2`, `BEAT_BACKEND="beat_this"`, `BEAT_THIS_CHECKPOINT="final0"`, `OUTPUT_PEAK_DBFS=-1.0`. |
| `analyze/beats.py` | 260 | working | The one real analysis module. `get_beats()` (Beat This / librosa, content-hashed JSON cache), `estimate_downbeats()`, `tempo_bpm()`, `qa_beats()`, `require_wav()`. |
| `clicks.py` | 50 | working | `make_clicks()`, `write_click_overlay()` — loud click on downbeats, quiet on other beats, normalised to `OUTPUT_PEAK_DBFS`. |
| `__init__.py`, `analyze/__init__.py` | 1 each | docstring | Package markers. |
| `audio_io.py` | 1 | **STUB** | Docstring only. |
| `separate.py` | 1 | **STUB** | Docstring only. |
| `render.py` | 1 | **STUB** | Docstring only. |
| `analyze/structure.py` | 1 | **STUB** | Docstring only. |

### Dependencies and Python version

- **Python 3.11** (3.11.13), Windows 11, CPU only. Pinned by `pytest.ini` (`pythonpath = src`) and README.
- `requirements.txt` — a full `pip freeze`, ~100 exact pins, with `--extra-index-url https://download.pytorch.org/whl/cpu`.
- Deliberate pins, each with a documented reason: `numpy==1.26.4`, `scipy==1.11.4` (msaf does `from scipy import inf`), `librosa==0.11.0`, `numba==0.68.0`, `torch==2.14.1+cpu` with `torchaudio==2.11.0+cpu` (mismatched **on purpose**, tested).
- Key libs: `demucs==4.1.0`, `beat-this==1.1.0`, `msaf==0.1.80`, `pedalboard==0.9.26`, `pytest==9.1.1`, `PyYAML==6.0.3`.
- `enum34` deliberately uninstalled; `pip check` warning about it is expected.
- **madmom is not used and not installed** (needs C++ build tools on Windows). Beat This replaces it.
- No `pyproject.toml`, no `environment.yml`, no lock file beyond the freeze.

### Data, outputs and tests

| Folder | Contents | In git? |
|---|---|---|
| `data/tracks/` | `Song1.mp3`, `Song2.mp3`, `Song3.mp3` (read-only originals) | no (gitignored) |
| `data/tracks_wav/` | 3 converted WAVs | no |
| `data/tracks.csv` | 3 rows: t01 Calvin Harris *Feel So Close*, t02 deadmau5 *Fifths*, t03 deadmau5 *Strobe*. All `bpm_guess=128`. `key_guess` empty for all three. | **yes** |
| `data/cache/features/` | 13 beat JSONs (t01–t03 × 4 backend/model combos, plus an old synthetic pair) | no |
| `data/cache/stems/` | **empty (.gitkeep only)** — Demucs never run on real tracks | no |
| `data/cache/wav/` | empty | no |
| `data/estimations/` | 3 stray `.jams` files — msaf leftovers from before the tempdir fix | no |
| `outputs/qa/` | `beat_qa.csv`, `beat_qa_details.json`, `msaf_qa.csv`, `listen_timestamps.txt` | no |
| `outputs/checks/` | 14 click-overlay WAVs | no |
| `outputs/mixes/` | **empty (.gitkeep only)** | no |
| `plans/handwritten/` | **empty (.gitkeep only)** | no |
| `logs/` | **empty (.gitkeep only)** | no |
| `tests/` | `test_beats.py` (14 tests), `test_render.py` (stub, 0 tests) | yes |
| `notes/SPIKE_NOTES.md` | ~290 lines: versions, 11+ problems and fixes, QA results, recommendations | yes |

---

## 2. Status table

Legend: **DONE** / **PARTIAL** / **NOT STARTED** / **UNCLEAR** (exists but cannot be confirmed without running).

### Milestone 1 — Environment spike and crude end-to-end run

| Item | Status | Evidence | What's missing |
|---|---|---|---|
| Demucs (htdemucs) separation into 4 stems | **NOT STARTED** | `src/djmix/separate.py` is a 1-line docstring; `scripts/separate_all.py` likewise. `demucs==4.1.0` installed and import-checked in `check_env.py:LIBRARIES`. `PROJECT_LOG.txt` STAGE 3 records Demucs separating 5 s of noise. | The entire wrapper. No `htdemucs` model name anywhere in the repo. Never run on the 3 real tracks. |
| Stems cached so separation does not re-run | **NOT STARTED** | `data/cache/stems/` holds only `.gitkeep`. | Everything. The caching *pattern* is proven in `beats.py:cache_path` (content-hash + version key) and can be copied. |
| madmom working, or librosa fallback | **DONE** | `beats.py:get_beats` → `_beats_with_beat_this` (default) / `_beats_with_librosa` (fallback), selected by `config.BEAT_BACKEND`. madmom deliberately dropped (`CLAUDE.md`, `SPIKE_NOTES.md`). Verified on 3 real tracks in `outputs/qa/beat_qa.csv`. | Nothing. Beat This substitutes for madmom and a real librosa fallback exists. |
| msaf segmentation, or fixed 16-bar fallback | **PARTIAL** | `msaf==0.1.80` installed; `scripts/msaf_qa.py:run_msaf` runs `sf` and `foote` and writes `outputs/qa/msaf_qa.csv`. `src/djmix/analyze/structure.py` is a stub. | No segmentation module in the library and no 16-bar fallback implemented. The QA script counts `n_fixed_16bar_blocks` but that is measurement, not a pipeline stage. **The QA verdict is that msaf is no better than chance** (see §5), so the fallback is the likely path. |
| Any run: two tracks → one output WAV | **NOT STARTED** | `outputs/mixes/` empty; `render.py`, `render_plan.py` stubs; `plans/handwritten/` empty. | The whole chain: separation, a plan file, and the renderer. This is the single biggest gap. |

### Milestone 2 — Analysis modules and feature summary

| Item | Status | Evidence | What's missing |
|---|---|---|---|
| Beats, downbeats and tempo | **DONE** | `beats.py:get_beats`, `beats.py:estimate_downbeats`, `beats.py:tempo_bpm` (measures over 8 beats to defeat the 20 ms grid rounding bias). Results for 3 tracks in `beat_qa.csv`. | Nothing for beats/tempo themselves. Caveat: t03 *Strobe* downbeats are REVIEW (see §5). |
| …tempo folded into 120–128 BPM | **NOT STARTED** | No folding function anywhere. `qa_beats` sets `half_double_flag` when tempo is within 3% of 2× or 0.5× `bpm_guess`, but only *reports* it. | A `fold_tempo()` that halves/doubles into the band. Detection logic already exists to build on (`beats.py:qa_beats`, lines ~228–233). |
| Key estimation from chroma | **NOT STARTED** | No chroma, Krumhansl or key code in the repo. `data/tracks.csv` `key_guess` column is empty for all 3 tracks. | Everything. |
| Harmonic clash score between two tracks | **NOT STARTED** | No such code. `rules.yaml` lists `key_clash_threshold: TBD` inside a commented block. | Everything, and the metric is undecided. |
| Per-bar energy | **PARTIAL** | `scripts/beat_qa.py:bar_low_energy` computes mean sub-150 Hz energy per bar; `beats.py:low_frequency_energy_at` does the per-beat version. | Both are **low-frequency only** (kick/bass), used for downbeat guessing and breakdown detection — not a general per-bar energy feature. Both live in the wrong place (one in a QA script). Needs promoting into a library module with full-band energy. |
| Vocal activity per bar from the vocal stem | **NOT STARTED** | No code. Depends on Demucs, which has not run. | Everything. |
| Structural sections | **PARTIAL** | Same as the msaf row above. | A `structure.py` implementation. |
| Tempo-gap check, rejects >6% naming both tempos | **NOT STARTED** | The 6% limit is stated in `CLAUDE.md` ("Project constraints") but appears in no code and not in `rules.yaml`. | Everything. Trivial once tempo folding exists. |
| Compact bar-indexed JSON feature summary per track | **NOT STARTED** | The only JSON written is the beat cache (`beats.py:get_beats`, step 3): `audio_path`, `backend`, `model`, `wrapper_version`, `beats`, `downbeats` — **time-indexed, not bar-indexed**, and beats-only. | The summary schema and writer. |

### Milestone 3 — LLM planner end-to-end on 3 pairs

| Item | Status | Evidence | What's missing |
|---|---|---|---|
| Plan JSON schema | **NOT STARTED** | No schema file. `rules.yaml` is `version: 0, status: draft` with every rule commented out. | Everything. |
| LLM call returning structured JSON | **NOT STARTED** | No LLM client, no SDK in `requirements.txt` (no `openai`, no `anthropic`). | Everything. |
| Provider and model used; how the key is loaded | **NOT STARTED** | `.env.example` contains only a commented `# LLM_API_KEY=` with the note *"not needed in week 1 (no LLM part yet)"*. No `python-dotenv` or `os.environ` read anywhere. | Provider/model undecided; no key-loading code. |
| Evidence of runs on track pairs | **NOT STARTED** | No saved plans, no mixes, no LLM logs. `logs/` is empty. | Everything. |

*This milestone is explicitly out of scope for the current phase per `CLAUDE.md`.*

### Milestone 4 — Validator and baseline

| Item | Status | Evidence | What's missing |
|---|---|---|---|
| Single shared rules file | **PARTIAL** | `rules.yaml` exists and is correctly declared the single source of truth in both `rules.yaml` and `.claude/skills/transition-rules/SKILL.md` ("This file only explains them and must never redefine values"). | **All values are commented out.** `version: 0`, `status: draft`. Nothing reads the file — `PyYAML` is installed but `yaml` is imported nowhere outside `check_env.py`'s import test. |
| Validator: schema, downbeat start, 8/16/32 bars, one bass at full gain, no vocal overlap, clash threshold, gains 0–1 | **NOT STARTED** | No validator module. The rules are drafted as comments in `rules.yaml` (`start_on_downbeat`, `allowed_lengths_bars: [8, 16, 32]`, `max_full_gain_bass: 1`, `allow_vocal_overlap: false`, `key_clash_threshold: TBD`, `gain_min/max`). | Everything. The rule list is drafted, which is a real head start. |
| Validator errors returned to the LLM for retry | **NOT STARTED** | — | Everything. |
| 3 attempts, 30 s timeout, fallback labelled "fallback" | **NOT STARTED** | — | Everything. |
| `LLM_ENABLED=false` kill switch | **NOT STARTED** | No such flag in `config.py` or `.env.example`. | Everything. |
| Rule-based baseline planner (tempo+key only) | **NOT STARTED** | — | Everything; also blocked on key estimation. |

### Renderer

| Item | Status | Evidence | What's missing |
|---|---|---|---|
| Time-stretch incoming track only, one constant ratio ≤6% | **NOT STARTED** | `render.py` is a stub. `pedalboard==0.9.26` installed; `PROJECT_LOG.txt` STAGE 3 records a working `pedalboard.time_stretch` test; README confirms the choice over Rubber Band. | The renderer. The library decision is made and proven. |
| Gain envelopes applied per stem | **NOT STARTED** | — | Everything; blocked on Demucs. |
| Output peak ≤ −1 dBFS, lowered and logged if clipping | **PARTIAL** | `config.OUTPUT_PEAK_DBFS = -1.0` exists and **is enforced and tested** — in the click writer, not the renderer: `clicks.py:write_click_overlay` lines 44–48, asserted by `tests/test_beats.py:test_click_overlay_peak_is_minus_1_dbfs`. | The renderer itself, and the "log when gain was lowered" half. The normalisation maths is proven and reusable. |
| Same plan → identical output | **NOT STARTED** | `tests/test_render.py` is a 1-line stub. | Everything. Note Demucs and Beat This are neural and need fixed seeds/caching for byte-identical runs. |

---

## 3. Later objectives (Step 3)

| Item | Status | Evidence |
|---|---|---|
| Three style profiles (smooth blend, bass swap, quick cut) | **NOT STARTED** | No mention in any file. Not in `rules.yaml`. |
| Gradio/Streamlit UI with plan view, edit, re-render | **NOT STARTED** | Neither library in `requirements.txt`. No UI code. |
| Re-render after one-field edit without re-running separation/analysis | **NOT STARTED** | No renderer. The caching design in `beats.py` would support this cleanly once stems and features are cached. |
| Automatic critic checks (clash, vocal overlap seconds, loudness jump) | **NOT STARTED** | No critic code. `qa_beats` is the only automatic checker and it checks beat tracking, not mixes. |
| Evaluation scripts for 8 pairs | **NOT STARTED** | Only 3 tracks exist (`data/tracks.csv`), which is at most 3 pairs. No eval script. |
| Listening test preparation | **PARTIAL** | Real, but for beat QA rather than mixes: `outputs/qa/listen_timestamps.txt` lists first downbeat / breakdown / outro per track, and 14 click-overlay WAVs sit in `outputs/checks/`. `PROJECT_LOG.txt` flags the listening check as still outstanding. |

---

## 4. MixMentor

**NOT FOUND.**

Searched: all file and directory names three levels deep under `Desktop`, `Documents` and `Downloads`;
full content search for `mixmentor` / `mix_mentor` / `mentor` across this repo's `src/`, `scripts/`,
`tests/`, `notes/`, `README.md`, `CLAUDE.md` and `PROJECT_LOG.txt`; and a content search of the
`Capstone_code` repo. Zero matches anywhere.

There is no offline RAG chatbot, no plan validator and no evaluation script in this repo under that
or any other name. Nothing to reuse from it, because it does not exist here.

**Two things worth flagging in case they are what you were thinking of:**

1. `.claude/skills/transition-rules/SKILL.md` is a Claude Code *skill* (a stub) that describes the
   transition rules and points at `rules.yaml` as the single source of truth. It is a rules-explainer
   for the assistant, not a chatbot, and contains no validator or eval code. It is the closest thing
   in this repo to a "mentor" component.
2. The unrelated `Capstone_code` project **does** contain a working RAG pipeline
   (`backend/rag/pipeline.py`, FAISS retrieval, LLM reranking), a safety/validator module
   (`backend/evaluation/safety_check.py`, `backend/shared/safety.py`) and evaluation scripts
   (`backend/evaluation/rq2_metrics.py`, `backend/evaluate_pipeline2.py`). If MixMentor was meant to
   be built on that, the *architecture* is reusable — a shared hard-constraint module used by both a
   generator and a validator is exactly the pattern milestone 4 needs — but none of that code is
   domain-applicable to DJ transitions, and it is a separate project with a separate git history.

If MixMentor exists, it is somewhere this audit could not see. Tell me where and I will look.

---

## 5. Tests and quality issues (most serious first)

### Tests that exist

`tests/test_beats.py` — **14 test functions**, all covering `djmix.analyze.beats` and `djmix.clicks`.
They use a synthetic 124 BPM kick-and-bass track built in `write_test_track()`, so they need no real
audio.

| Group | Tests | Covers |
|---|---|---|
| Downbeat estimation | `test_estimate_downbeats_picks_offset_with_most_bass` | Offset with most sub-150 Hz energy is chosen. |
| librosa backend | `test_librosa_backend_finds_tempo_and_downbeats` | Tempo within 2 BPM, downbeats within 70 ms. |
| Caching | `test_second_call_uses_cache_and_force_recomputes` | Monkeypatches the backend to raise, proving the cache is used and `--force` bypasses it. |
| Cache keying | `test_cache_path_changes_with_backend_model_and_content` | Path changes with backend, model, wrapper version and **file content**; stable otherwise. |
| Input guard | `test_non_wav_input_gives_clear_error`, `test_unknown_backend_raises` | `.mp3` rejected with a `convert_to_wav` hint; unknown backend raises. |
| Clicks | `test_downbeat_clicks_are_louder_than_beat_clicks`, `test_click_overlay_peak_is_minus_1_dbfs` | Downbeat ≥2× beat click; output peak exactly −1 dBFS. |
| Beat This | `test_beat_this_backend_returns_seconds` | Sorted times inside the track. Gated on the model being downloaded — it **did** run on this machine. |
| `qa_beats` | 5 tests: clean grid passes; double tempo flagged; missing beat → REVIEW; beats/bars disagreement → REVIEW; 20 ms grid rounding does not bias tempo | The QA logic, including the regression that caused the 130.43 BPM bug. |

`tests/test_render.py` is a 1-line docstring — it collects **zero** tests.

### Test run — verified 12 November 2026

Both were run once with approval, using `.venv\Scripts\python.exe`. **Both pass.** This confirms
`PROJECT_LOG.txt` STAGE 5 (`pytest → WORKED (14 of 14)`, `check_env.py → PASS`) still holds a month
later, so the pinned environment has not drifted.

```
python -m pytest -v     ->  14 passed, 3 warnings in 54.06s
python scripts/check_env.py  ->  RESULT: PASS  (exit code 0)
```

- **pytest: 14 passed, 0 failed, 0 skipped.** `test_beat_this_backend_returns_seconds` was *not*
  skipped — the `final0` checkpoint is cached locally, so the neural backend was genuinely exercised.
- Three `DeprecationWarning`s (`aifc`, `audioop`, `sunau` imported by `audioread` under librosa).
  Harmless now, but those modules are **removed in Python 3.13** — a reason to stay on 3.11 until
  librosa is upgraded.
- **check_env.py: 18 PASS, 2 WARN, 0 FAIL**, exactly the two WARNs the README predicts: the
  deliberate `torch 2.14.1+cpu` / `torchaudio 2.11.0+cpu` mismatch, and `rubberband` not on PATH
  (not needed — `pedalboard.time_stretch` confirmed available). Python 3.11.13, ffmpeg found at
  `C:\ProgramData\chocolatey\bin\ffmpeg.EXE`, soundfile read an MP3, Beat This `final0` cached,
  torch device `cpu`.

Everything the renderer and separator will depend on — Demucs 4.1.0, pedalboard time-stretch,
ffmpeg — is confirmed importable and working **today**. Phase A below is not blocked by the
environment.

> **Does any test check that the validator rejects known-bad plans?**
> **No.** There is no validator and no plan schema, so there is nothing to reject. The nearest
> equivalent is the `qa_beats` group: four of its five tests feed *deliberately broken* beat grids
> (double tempo, a deleted beat, mismatched bars) and assert `verdict == "REVIEW"`. That is a good
> template for the validator tests — build the validator's bad-plan tests the same way.

### Secrets

**None found. This is clean.**

- No `.env` file exists; `.env.example` holds only a commented key *name*.
- No API keys, tokens, `sk-…` strings or credentials in any tracked file.
- `.gitignore` correctly excludes `.env`, `data/tracks/`, `data/tracks_wav/`, `data/cache/`,
  `data/estimations/`, `outputs/`, `logs/` and `.venv/`.
- Git history confirms no `.env` and **no copyrighted audio** was ever committed, on any branch.

### Quality issues

1. **Eight stub files are indistinguishable from real modules until opened.** `separate.py`,
   `audio_io.py`, `render.py`, `analyze/structure.py`, `scripts/separate_all.py`,
   `scripts/render_plan.py`, `scripts/spike_one_track.py`, `tests/test_render.py` each contain one
   docstring. `README.md` documents `separate_all.py` and `render_plan.py` in its Layout section
   without marking them unimplemented, and the Pipeline section marks only step 4 as *"not built
   yet"* — steps 2 and 5 are equally unbuilt. **Risk:** you or a marker reads the README and
   believes separation and rendering work. Add `raise NotImplementedError` to each stub, or a
   `TODO (week N)` line in the docstring.

2. **`rules.yaml` is the declared single source of truth but holds no values.** Every rule is
   inside a `#` block. Nothing in the codebase reads it. Milestone 4 depends on prompt, validator
   and baseline all reading one file — the file is in place, which is good, but until it has live
   keys the "single source of truth" claim is aspirational. Uncomment and fill it before writing
   anything that consumes rules, so the three consumers are never written against different values.

3. **Duplicated low-frequency-energy logic.** `beats.py:low_frequency_energy_at` (per beat) and
   `scripts/beat_qa.py:bar_low_energy` (per bar) are near-identical: same STFT (`n_fft=2048`,
   `hop=512`), same 150 Hz cut, same 22050 Hz load. Two copies of the same DSP will drift. Fold into
   one library function taking a time grid, and let both callers use it. This function is also the
   natural seed for milestone 2's per-bar energy feature.

4. **Rules live in three places and are already slightly inconsistent.** The 6% tempo gap, 120–128
   BPM band, −1 dBFS peak and "incoming track only" stretch are prose in `CLAUDE.md`; `-1 dBFS` is
   also a live constant in `config.py`; the transition rules are commented YAML in `rules.yaml`; and
   `SKILL.md` narrates them again. The 6% gap and the BPM band appear in **no** code and **not** in
   `rules.yaml`. When you fill `rules.yaml`, move the numeric project constraints in there too and
   have `config.py` read them, so there is one place to change.

5. **A QA script holds pipeline-grade logic.** `beat_qa.py:bar_low_energy` and
   `longest_low_energy_run` (breakdown detection) are real analysis features sitting in a throwaway
   QA script. Breakdown detection in particular is close to what structure segmentation needs.
   Promote both into `src/djmix/analyze/` before building on them.

6. **`msaf_qa.py` calls `qa_beats()` just to extract a tempo** (line ~88:
   `bpm = qa_beats(beats, downbeats)["bpm_from_beats"]`), running the whole QA battery and
   discarding the verdict. Call `tempo_bpm()` directly.

7. **Three stray `.jams` files in `data/estimations/`** — leftovers from before the msaf tempdir fix
   (`PROJECT_LOG.txt` STAGE 5, `msaf_qa.py:run_msaf` docstring). Gitignored and harmless, but dead
   files that no longer have a producer. Safe to delete (I have not).

8. **Hard-coded paths: none.** Every path derives from `config.ROOT = Path(__file__).resolve().parents[2]`.
   Scripts use `sys.path.insert(0, parents[1] / "src")`. **This is portable and correct.** The only
   machine-specific assumptions are documented and deliberate: the `+cpu` torch wheels and the
   Windows-only testing note in the README, both with macOS instructions given.

9. **`torch`/`torchaudio` are deliberately mismatched** (2.14.1 vs 2.11.0). Documented in three
   places and `check_env.py` WARNs about it by design. Not a defect — but it is a latent upgrade
   trap, and `CLAUDE.md` rightly forbids changing it without re-running `check_env.py` and the
   Demucs test.

### Known-bad findings already recorded by the project (not new, but material)

- **t03 *Strobe* downbeats are wrong with Beat This.** `beat_qa.csv`: `fraction_4beat_bars` 0.347,
  bar tempo 255.32 vs beat tempo 128.34 — a 98.9% disagreement. Models `final1` (0.31) and `final2`
  (0.376) are no better. librosa gets 1.0 on the same track. Beat *tempo* is right on all three
  tracks for both backends.
- **msaf is no better than chance.** `msaf_qa.csv`: fraction of boundaries on the 16-bar grid is
  0.0, 0.0, 0.2, 0.222, 0.2, 0.083 against a chance baseline of 0.1875. `SPIKE_NOTES.md`
  recommends dropping msaf; `PROJECT_LOG.txt` lists the decision as still open. Dropping it would
  also release the `scipy==1.11.4` / `numpy==1.26.4` pins, which exist solely for msaf.
- **The listening check has not been done.** Automatic checks cannot confirm the downbeat is on the
  real musical "1". `PROJECT_LOG.txt` lists this first under "Not finished".

---

## 6. Evidence artifacts for your progress report

**Code and documentation (in git):**
- `src/djmix/analyze/beats.py` — 260 lines, the finished beat/downbeat module with caching and QA.
- `tests/test_beats.py` — 14 tests, including 5 regression tests on `qa_beats`.
- `notes/SPIKE_NOTES.md` — ~290 lines: machine spec, pinned versions with reasons, 11+ problems and
  their fixes, QA results, and explicit recommendations.
- `PROJECT_LOG.txt` — 6 stages, each with "what I asked / what was done / problems / mini tests
  (WORKED or FAILED) / result", plus a "WHERE THINGS STAND NOW" section. This is strong evidence of
  method, and it honestly records a FAILED stage (STAGE 3, not committed because `check_env.py`
  did not pass).
- `requirements.txt` — ~100 exact pins with a commented rationale for each deliberate choice.
- `README.md` — reproducible setup, seven numbered steps, Windows-tested with a macOS note.

**Results (on disk, gitignored — copy them out before you submit):**
- `outputs/qa/beat_qa.csv` — 8 rows: 3 tracks × 2 backends, plus the final1/final2 escalation on
  t03. Includes BPM from beats and bars, 4-beat-bar fraction, steadiness CV, verdict, inference time.
- `outputs/qa/beat_qa_details.json` — the full `qa_beats` dict per run.
- `outputs/qa/msaf_qa.csv` — 6 rows, the msaf-vs-chance comparison with the boundary times.
- `outputs/qa/listen_timestamps.txt` — per-track first downbeat, breakdown and outro timestamps.
- `outputs/checks/*.wav` — 14 click-overlay files for listening checks.
- `data/cache/features/t0{1,2,3}/*.json` — 12 cached beat results, content-hash named.

**Verified test output (12 November 2026, reproducible):** `pytest -v` → **14 passed** in 54 s, none
skipped; `scripts/check_env.py` → **RESULT: PASS**, exit 0, 18 PASS / 2 expected WARN. Worth quoting
in the report: the environment pinned on 15 October still passes unchanged a month later.

**Good talking points:** the tempo-rounding bug and its fix (every track read 130.43 BPM from
`60/median(interval)` on a 20 ms grid; fixed by measuring across 8 beats, with
`test_qa_tempo_is_not_biased_by_20ms_time_grid` locking it in); the evidence-led decision to drop
madmom for Beat This; and measuring msaf **against a chance baseline** rather than eyeballing it.

**Not available:** no rendered mixes, no plan JSONs, no rationales, no LLM logs, no retry/fallback
logs, no feature summaries, no stems. `logs/`, `outputs/mixes/` and `plans/handwritten/` are empty.

**Git history** — 3 commits, all on **15 October 2026**, branch `main`, **no remote configured**
(nothing is backed up off this laptop):

| Commit | Time | What landed |
|---|---|---|
| `65bc938` first | 02:49 | Full skeleton: 27 files. `CLAUDE.md`, `README.md`, `rules.yaml`, `requirements.txt`, `pytest.ini`, `check_env.py`, the first `beats.py` + `clicks.py`, `test_beats.py`, and the stubs that are still stubs today. |
| `3c2a0aa` | 03:35 | Week 1 fixes + real-track QA: `convert_to_wav.py`, `beat_qa.py`, `msaf_qa.py`; WAV-only rule, `qa_beats()`, content-hash cache keys; `beats.py` and `test_beats.py` substantially extended. |
| `3719f2a` HEAD | 03:56 | `PROJECT_LOG.txt` added. |

Working tree is clean. The three-commit history covers one working session; stages 1–3 of the
project log predate the first commit.

---

## 7. Suggested order for the remaining work

Smallest step first, each one ending in something you can show or hear. Steps 1–4 are the crude
end-to-end run; nothing before step 9 needs an LLM.

**Phase A — get a sound out of the machine (milestone 1)**

1. **Decide the msaf question first (30 min, no code).** Your own QA says it is no better than
   chance. Dropping it releases the `scipy==1.11.4` and `numpy==1.26.4` pins, which exist only for
   msaf, and deletes a dependency you would otherwise carry all year. Record the decision in
   `PROJECT_LOG.txt`, keep `msaf_qa.csv` as the evidence, and plan on fixed 16-bar blocks.
2. **Do the listening check (1 hour, no code).** The click files and timestamps are already waiting.
   This is the last open question from week 1, and it decides whether t03 *Strobe* is usable — which
   decides whether you have 3 usable tracks or 2. Do it before building anything on the beat grid.
3. **Implement `separate.py` + `separate_all.py` (half a day).** `htdemucs`, 4 stems, cached to
   `data/cache/stems/<track_id>/`. Copy the cache-key pattern from `beats.py:cache_path` verbatim —
   content hash plus a wrapper version. Run it on all 3 tracks (slow: ~1.4× real time on your CPU,
   so budget ~45 min for three 6-minute tracks). **Deliverable: 12 stem WAVs you can listen to.**
4. **Implement `render.py` + `render_plan.py` against a hand-written plan (1–2 days).** Hard-code
   nothing clever: read a plan JSON, load stems, apply per-stem gain envelopes, one constant
   time-stretch on the incoming track via `pedalboard.time_stretch`, normalise to
   `config.OUTPUT_PEAK_DBFS`, write to `outputs/mixes/`. Reuse the peak maths from
   `clicks.py:write_click_overlay` lines 44–48 — it is already tested. Write the plan by hand into
   `plans/handwritten/`. **Deliverable: milestone 1 complete — two tracks in, one WAV out.**
5. **Fill `tests/test_render.py`.** At minimum: output peak ≤ −1 dBFS, output length matches the
   plan, and same plan → identical bytes. The determinism test will tell you early whether stem
   caching is doing its job.

**Phase B — the features the planner will need (milestone 2)**

6. **Promote and unify the energy code.** One library function for low-frequency energy on a time
   grid (kills duplication issue 3), plus full-band per-bar energy. Move
   `longest_low_energy_run` into `analyze/` too.
7. **Tempo folding + the 6% gap check.** Small and self-contained. `qa_beats`'s half/double
   detection is most of the logic. The gap check must name both tempos in its error message.
8. **Key from chroma (Krumhansl), then the clash score.** Fill `key_guess` in `tracks.csv` as you
   go so you have a hand-check. Then the bar-indexed JSON feature summary, which is what the LLM
   actually sees — design it only once you know every field it must carry.

**Phase C — rules, then the planner (milestones 4 then 3)**

9. **Fill `rules.yaml` and write the validator and the rule-based baseline — before any LLM code.**
   Build the bad-plan tests the way the `qa_beats` tests are built: feed deliberately broken plans
   (off-downbeat start, 12-bar length, two bass stems at full gain, overlapping vocals, gain 1.5)
   and assert rejection. The baseline planner uses the same schema and the same renderer, so you get
   a working system with zero LLM risk — and a control condition for your evaluation.
10. **Only then add the LLM planner**: schema-constrained call, validator errors fed back,
    3 attempts, 30 s timeout, fall back to the baseline from step 9 and label it `"fallback"`.
    Add the `LLM_ENABLED=false` kill switch in the same commit as the first API call, not later.

**Housekeeping, worth 20 minutes today:** put `raise NotImplementedError` in the eight stubs so
nothing looks finished that is not; mark the unbuilt stages in the README's Layout and Pipeline
sections; and **add a git remote and push** — three commits of real work exist in exactly one place.

# BUILD WALKTHROUGH — how prototype v0 actually works

A read-only walkthrough of the codebase, written to be explained out loud. Every claim
below points at a file and a function, or at a file on disk. Where something could not be
confirmed from the code or the outputs, it says **not confirmed** instead of guessing.

Written: 12 November 2026, against the working tree as it stands (no files were changed,
nothing was re-run except `pytest --collect-only` and small read-only Python snippets).

---

## 0. How to read this

### 0.1 Milestone names

You asked for four milestones. The codebase and `PROJECT_LOG.txt` use a slightly different
numbering (build *steps* 1–6). This is the mapping:

| Your milestone | Build steps in `PROJECT_LOG.txt` | Main files |
|---|---|---|
| **M1** separation + renderer | step 1 (STAGE 9), step 3 (STAGE 11) | `separate.py`, `audio_io.py`, `render.py` |
| **M2** analysis + feature summary | step 4 (STAGE 12, closed in STAGE 15) | `analyze/beats.py`, `analyze/key.py`, `analyze/energy.py`, `analyze/structure.py`, `scripts/make_features.py` |
| **M3** LLM planner | step 6 (STAGE 14) | `llm.py`, `planners/llm_planner.py`, `scripts/plan_llm.py` |
| **M4** validator + baseline | step 2 (STAGE 10), step 5 (STAGE 12) | `tempo.py`, `plan.py`, `planners/baseline.py`, `validate.py`, `rules.yaml` |

Two modules are shared and are documented under M4 even though M1 uses them:
`src/djmix/plan.py` (the plan file format and the gain-envelope maths) and
`src/djmix/tempo.py` (the tempo fit that produces the stretch ratio). M1 only *reads* what
those two produce.

### 0.2 Audio vocabulary, explained once

Every term below is used throughout the code. They are all defined here so the milestone
sections can stay about the design.

| Term | What it means |
|---|---|
| **Sample** | One number describing the air pressure at one instant. 44 100 of them per second per channel here (`config.SAMPLE_RATE`, `src/djmix/config.py:17`). |
| **Stereo / channels** | Two parallel streams, left and right. Arrays in this project are always shaped `(frames, channels)` — see the docstring of `src/djmix/audio_io.py:1`. |
| **float32** | Each sample stored as a 32-bit decimal number. Normal audio sits in −1.0…+1.0, but float32 can hold values far outside that without damage. 16-bit integer audio cannot: anything above 1.0 is **clipped** (flattened), which sounds like distortion. |
| **Peak** | The largest absolute sample value in a signal. |
| **dBFS** (decibels full scale) | Loudness on a logarithmic scale where 0 dBFS is the maximum a digital file can hold and everything quieter is negative. −6 dBFS is half the amplitude; −20 dBFS is one tenth. Used because loudness is multiplicative, so a linear number hides the difference between −20 and −40. |
| **RMS** (root mean square) | `sqrt(mean(sample²))` — an average energy level over a stretch of audio, as opposed to the single loudest peak. `src/djmix/analyze/energy.py:26`. |
| **LUFS** (loudness units full scale) | A loudness measurement that filters the audio the way a human ear weights frequencies and ignores quiet gaps. Two tracks at the same LUFS sound equally loud; two tracks at the same RMS often do not. Measured by `pyloudnorm` in `src/djmix/planners/baseline.py:92`. |
| **LU** | The unit of a LUFS *difference*. 1 LU = 1 dB of perceived loudness. |
| **Beat** | One pulse of the rhythm — what you tap your foot to. |
| **Bar** (measure) | A group of beats. This project is 4/4 only, so one bar = 4 beats (`BEATS_PER_BAR`, `src/djmix/analyze/beats.py:26`). |
| **Downbeat** | Beat 1 of a bar — the "one" a DJ counts. Aligning downbeats is what makes two tracks sound like one record. |
| **BPM** (beats per minute) | Tempo. At 128 BPM one beat is 60/128 = 0.469 s and one bar is 1.875 s (`tempo.bar_seconds`, `src/djmix/tempo.py:168`). |
| **Phrase** | A group of bars that the music is built from. House and EDM change on 8- and 16-bar phrases, which is why the allowed transition lengths are 8, 16 and 32 bars (`rules.yaml:25`). |
| **Stem** | One instrument group isolated out of a finished mix. Demucs produces four: drums, bass, other, vocals (`STEM_NAMES`, `src/djmix/separate.py:36`). |
| **Source separation** | The act of splitting a finished mix back into stems, using a neural network — here Demucs `htdemucs` (`config.DEMUCS_MODEL`, `src/djmix/config.py:28`). |
| **Time stretch** | Changing how fast audio plays *without* changing its pitch. Done by `pedalboard.time_stretch` in `render.stretch` (`src/djmix/render.py:113`). |
| **Cue point** | The exact moment in a track where the transition starts. Always a downbeat here (`rules.yaml:17`). |
| **Crossfade** | Fading one track down while fading the other up. |
| **Gain** | A multiplier applied to audio. 1.0 = unchanged, 0.0 = silence, 0.5 = half amplitude (−6 dB). |
| **Gain envelope** | A list of `[bar, gain]` breakpoints describing how a gain changes over the transition. Defined in the docstring of `src/djmix/plan.py:42`. |
| **Chroma** | How much of each of the 12 pitch classes (C, C♯, D …) is present in some audio, ignoring which octave. The input to key detection (`analyze/key.py:108`). |
| **Camelot wheel** | A DJ notation for musical key: a clock face of 12 hours, with `A` for minor keys and `B` for major. Keys next to each other mix cleanly. `analyze/key.py:30-35`. |
| **Cross-correlation** | Sliding one signal past another and measuring the match at each shift, to find how far apart they are. Used by the alignment check (`render.best_lag`, `src/djmix/render.py:259`). |
| **Drift** | Two tracks slowly pulling apart because the stretch ratio is slightly wrong. It grows every bar. |
| **Offset** | A constant head start or lag between two tracks. It does not grow. |
| **Flam** | Two drum hits close enough to be heard as one smeared hit instead of two. The 10 ms / 25 ms thresholds in `config.py:95-96` are about this. |

### 0.3 The whole pipeline, in order

```
data/tracks/Song1.mp3                        (original, READ-ONLY)
      │  scripts/convert_to_wav.py  (ffmpeg)
      ▼
data/tracks_wav/Song1.wav                    (44.1 kHz stereo WAV — the only input anything else reads)
      │
      ├─► analyze/beats.get_beats()  ──────► data/cache/features/t01/beats_beat_this_final0_v2_<hash>.json
      │                                       (beat times + downbeat times, in seconds)
      │
      └─► separate.get_stems()  ────────────► data/cache/stems/t01/<key>/{drums,bass,other,vocals}.wav + meta.json
                                                   │
                                                   ▼
                        scripts/make_features.py ──► outputs/features/t01.json   (per-bar energy / vocal / bass / key / sections)
                                                   │
             ┌─────────────────────────────────────┴──────────────────────────────┐
             ▼                                                                    ▼
  scripts/make_plan.py (rule-based)                            scripts/plan_llm.py (LLM)
  planners/baseline.make_baseline_plan()                       planners/llm_planner.plan_with_llm()
             │                                                                    │
             ▼                                                                    ▼
  plans/baseline/t01_to_t02.json                               plans/llm/t01_to_t02.json
             │                        both are checked by validate.validate()      │
             │                        against rules.yaml                           │
             ├────────────────────────────┬───────────────────────────────────────┘
             ▼                            ▼
  scripts/render_plan.py           scripts/render_naive.py  (baseline plans only)
  render.render_plan()             render_naive.render_naive()
             │                            │
             ▼                            ▼
  outputs/mixes/t01_to_t02_baseline.wav   outputs/mixes/t01_to_t02_naive.wav
  outputs/mixes/t01_to_t02_llm.wav
  outputs/qa/alignment.csv  /  outputs/qa/alignment_llm.csv
```

The commands, in the order `PROGRESS_SUMMARY.md:§7` gives them:

```bash
python scripts/check_env.py
python -m pytest
python scripts/separate_all.py
python scripts/make_plan.py --all --check
python scripts/render_plan.py --all
python scripts/render_naive.py --all
python scripts/make_features.py --all
python scripts/check_keys.py
python scripts/plan_llm.py --all
python scripts/render_plan.py --dir plans/llm --csv outputs/qa/alignment_llm.csv
```

(`PROGRESS_SUMMARY.md` writes the third line as `separate_all.py --all`, which is not a real
flag — see Discrepancy **D6**.)

---

# M1 — Separation and the renderer

## M1.1 Purpose

A finished track is one stereo file in which the kick, the bassline, the synths and the
voice are already mixed together and cannot be touched separately. A DJ needs to touch them
separately: the whole point of a good transition is to drop one track's bass out at the
exact moment the other's comes in, and to make sure two voices never sing at once.
**Separation** splits each track back into four stems so the planner has something to
control. The **renderer** is the other half: it takes a plan written as JSON, loads the
right stems, speeds up the incoming track so its bars line up with the outgoing one's,
applies a gain curve to each of the eight stems, sums them, and writes one WAV. It is
deliberately dumb — it makes no musical decisions at all, so that every musical decision
lives in the plan and can be inspected.

## M1.2 Data flow

**Separation** — `src/djmix/separate.py`, driven by `scripts/separate_all.py`.

| | |
|---|---|
| In | `data/tracks_wav/Song1.wav` (44.1 kHz stereo), plus a region `(start_s, end_s)` |
| Out | `data/cache/stems/<track_id>/<key>/drums.wav`, `bass.wav`, `other.wav`, `vocals.wav`, `meta.json` |
| Cache key | `<model>_v<WRAPPER_VERSION>_<sha1[:12]>_<region>_<start>-<end>` — built in `separate.cache_dir` (`src/djmix/separate.py:108`) |

The five region folders that exist on disk right now:

| Track | Folder under `data/cache/stems/` | Region |
|---|---|---|
| t01 | `t01/htdemucs_v1_4dea9413c24c_head_0.0-120.0/` | 0–120 s |
| t01 | `t01/htdemucs_v1_4dea9413c24c_tail_126.4-246.4/` | 126.4–246.4 s |
| t02 | `t02/htdemucs_v1_e610250334cf_head_0.0-120.0/` | 0–120 s |
| t02 | `t02/htdemucs_v1_e610250334cf_tail_258.9-378.9/` | 258.9–378.9 s |
| t04 | `t04/htdemucs_v1_5549751a9650_full_0.0-198.4/` | 0–198.384 s (whole track) |

Each folder's `meta.json` is the stage's JSON output (written at `src/djmix/separate.py:186`).
The field the renderer actually needs is `region.start_s`: plan times are in *whole-track*
seconds, but a stem file's first sample is at `start_s`, so the renderer subtracts it
(`render.load_stems`, `src/djmix/render.py:60`).

**Rendering** — `src/djmix/render.py`, driven by `scripts/render_plan.py`.

| | |
|---|---|
| In | a plan JSON (`plans/baseline/*.json` or `plans/llm/*.json`) + the cached stems |
| Out | `outputs/mixes/<pair>_<planner>.wav` (44.1 kHz stereo **16-bit** PCM) |
| Also out | one row per render appended to `outputs/qa/alignment.csv` (or `alignment_llm.csv` via `--csv`) |

The output layout, from the module docstring at `src/djmix/render.py:3`:

```
| lead-in 8 bars | transition 16 bars | lead-out 8 bars |   = 32 bars ≈ 60 s at 128 BPM
|  outgoing only |   both, crossfaded |  incoming only  |
                 ^ bar 0 of every gain envelope
```

## M1.3 Code map

| File:line | Function | What it does |
|---|---|---|
| `src/djmix/audio_io.py:19` | `wav_info` | Reads duration / sample rate / channels from the WAV header only — instant even on a 60 MB file. |
| `src/djmix/audio_io.py:29` | `load_wav` | Reads a WAV, optionally only the span `[start_s, end_s]`; always returns `(frames, channels)` float32. Refuses anything that is not `.wav`. |
| `src/djmix/audio_io.py:69` | `save_wav` | Writes an array to WAV; `subtype="FLOAT"` by default (32-bit float). |
| `src/djmix/separate.py:42` | `region_bounds` | Given a duration and a role, returns the first or last `REGION_SECONDS` of the track. |
| `src/djmix/separate.py:59` | `needed_regions` | Decides whether a track needs a head, a tail, both, or one `full` region (when head and tail overlap). |
| `src/djmix/separate.py:94` | `roles_from_pairs` | Works out from `config.V0_PAIRS` which tracks are outgoing, incoming, or both. |
| `src/djmix/separate.py:108` | `cache_dir` | Builds the cache folder name from model + wrapper version + file hash + region bounds. |
| `src/djmix/separate.py:125` | `get_stems` | The single entry point: cache hit → return `meta.json`; cache miss → separate, write 4 WAVs + `meta.json`. |
| `src/djmix/separate.py:191` | `_cache_is_complete` | True only if `meta.json` **and** all four stem WAVs exist, so a Ctrl-C'd run is redone. |
| `src/djmix/separate.py:214` | `_run_demucs` | The actual model call: transpose, standardise, `apply_model(..., shifts=0)`, un-standardise. |
| `scripts/separate_all.py:42` | `build_jobs` | Turns `tracks.csv` + `V0_PAIRS` into the list of (track, region) jobs. |
| `scripts/separate_all.py:79` | `print_plan` | Prints the region table and the time estimate (`--dry-run` stops here). |
| `src/djmix/render.py:34` | `find_stem_region` | Finds the one cached region folder that fully covers a span; returns `(folder, region_start_s)`. |
| `src/djmix/render.py:60` | `load_stems` | Loads all four stems for a span, converting whole-track seconds into offsets inside the stem files. |
| `src/djmix/render.py:80` | `envelope_to_samples` | Turns a `[bar, gain]` envelope into one gain value per sample, ramping instant steps over `RAMP_MS`. |
| `src/djmix/render.py:113` | `stretch` | Time-stretches by a constant ratio; returns the input untouched when the ratio is exactly 1. |
| `src/djmix/render.py:140` | `render_plan` | The renderer proper: build the output buffer, place both tracks, normalise, save. |
| `src/djmix/render.py:236` | `drum_envelope` | A smoothed loudness envelope of a signal, decimated to 1 kHz, for the alignment check. |
| `src/djmix/render.py:259` | `best_lag` | Cross-correlates two envelopes over a window; returns `(lag_ms, confidence)` or `(None, …)`. |
| `src/djmix/render.py:298` | `measure_offset_and_drift` | Measures the lag over the first half and the second half of the transition; drift = the difference. |
| `src/djmix/render.py:328` | `measure_drift` | **Dead code** — the earlier bar-by-bar version, no longer called (Discrepancy **D1**). |
| `src/djmix/render.py:377` | `predict_drift` | Predicts drift from the downbeat grid and the ratio, independently of the audio. |
| `src/djmix/render.py:401` | `check_alignment` | Compares predicted vs measured and returns PASS / WARN / FAIL / CHECK BY EAR. |
| `scripts/render_plan.py:24` | `downbeats_for` | Loads both tracks' cached downbeats for `check_alignment`. |
| `scripts/render_naive.py:31` | `render_naive` | The comparison mix: full mixes, equal-gain crossfade, no level matching. |

## M1.4 How it works, step by step

### Separation

1. **Work out which regions are needed.** `roles_from_pairs` (`separate.py:94`) walks
   `config.V0_PAIRS = [("t01","t02"), ("t02","t04"), ("t04","t01")]`. Because those three
   pairs form a cycle, every track is both outgoing and incoming, so every track needs two
   regions: its first 120 s (as an incoming track) and its last 120 s (as an outgoing one).
2. **Merge overlapping regions.** `needed_regions` (`separate.py:59`) checks
   `head_end >= tail_start`. t04 is 198.384 s long, so its head (0–120) and tail
   (78.4–198.4) overlap and it is separated once as a single `full` region. t01 is
   246.364 s, so head (0–120) and tail (126.364–246.364) leave a 6.4 s gap and stay
   separate. This gap is real and it later constrains where a cue may be placed (see
   `check_span_in_one_region`, M4).
3. **Check the cache.** `cache_dir` (`separate.py:108`) hashes the WAV's bytes with SHA-1
   and takes the first 12 hex characters (`file_sha1`, `analyze/beats.py:100`). Model name,
   wrapper version, hash and region bounds all go into the folder name, so editing the
   audio, changing the model or moving the region cannot silently reuse the wrong stems.
4. **Run Demucs.** `_run_demucs` (`separate.py:214`) does three things that matter:
   - transposes `(frames, channels)` → `(channels, frames)`, because Demucs wants it that
     way, and back again afterwards;
   - **standardises** the input — subtract the mean and divide by the standard deviation of
     the mono mixdown, then undo it on the output (`separate.py:251-264`). This is exactly
     what Demucs' own `separate.py` does; skipping it gives stems at the wrong level;
   - passes `shifts=0`.
5. **Write the stems as 32-bit float** (`save_wav` default, `audio_io.py:69`), plus
   `meta.json`.

### Rendering

`render_plan` (`render.py:140`):

1. **Set up the output grid.** Everything is measured in the *outgoing* track's bars:
   `bar_seconds = plan["transition"]["bar_seconds"]`, `total_bars = 8 + 16 + 8 = 32`,
   `total_samples = round(32 × bar_seconds × 44100)` (`render.py:150-152`). An all-zeros
   float32 buffer of that size is allocated.
2. **For each of the two tracks:**
   a. Ask `plan.required_span` (`plan.py:137`) which seconds of the original track are
      needed. For the outgoing track that is `cue − 8 bars` to `cue + 16 bars`; for the
      incoming track `cue` to `cue + 24 bars`, measured in **its own** bar length.
   b. Load the four stems for that span (`load_stems`, `render.py:60`).
   c. If this is the incoming track, time-stretch every stem by the one constant ratio
      (`stretch`, `render.py:113`).
   d. Keep an untouched copy of the **drums** stem before any gain is applied
      (`render.py:178-181`) — the alignment check needs raw drums, because crossfade ramps
      would otherwise dominate the measurement.
   e. Convert that stem's envelope into a per-sample gain curve and multiply
      (`envelope_to_samples`, `render.py:80`), then add the four stems together.
   f. Multiply the sum by the track's `level_gain` (the LUFS match, `render.py:190`).
   g. Add it into the output buffer at offset 0 (outgoing) or at the start of the
      transition (incoming), trimming anything past the end (`render.py:192-195`).
3. **Normalise once, at the very end** (`render.py:198-205`).
4. **Save as 16-bit PCM** (`render.py:224`).

#### The key formulas

**Bar length.** `tempo.bar_seconds` (`tempo.py:168`):

```
bar_seconds = 60 × 4 / bpm            # 4 beats per bar
```

At 127.9612 BPM (t01's fitted tempo) that is 1.875569 s, which is exactly the
`bar_seconds` recorded in `plans/baseline/t01_to_t02.json`.

**Stretch ratio.** `tempo.stretch_ratio` (`tempo.py:121`):

```
ratio = outgoing_bpm / incoming_bpm
```

`ratio > 1` means the incoming track must play **faster**; `< 1` slower. Only the incoming
track is ever stretched (project constraint). `pedalboard.time_stretch(stretch_factor=r)`
makes the audio `1/r` times as long, which is why
`test_stretching_faster_makes_the_audio_shorter` (`tests/test_render.py:225`) asserts
`len(out) ≈ len(audio) / 1.05`.

**Gain envelope interpolation.** `plan.gain_at` (`plan.py:71`). Given breakpoints sorted by
bar:

```
before the first breakpoint      → hold the first gain          (this is the lead-in)
exactly on the first bar         → the LAST breakpoint on that bar wins
at or past the last breakpoint   → hold the last gain
between two breakpoints b0,b1    → g0 + (bar − b0)/(b1 − b0) × (g1 − g0)   (straight line)
two breakpoints on the same bar  → an instant step; the later value wins
```

The function scans **from the right** (`plan.py:105`) precisely so that "the later value
wins" falls out naturally at a shared bar.

**Click-free steps.** `envelope_to_samples` (`render.py:80`) first evaluates `gain_at` at
every sample, then for each bar returned by `plan.step_bars` (`plan.py:121`) it replaces a
window of `±RAMP_MS/2` around the step with a straight line
(`np.linspace`, `render.py:107`). With `RAMP_MS = 5.0` and 44 100 Hz that window is
`half = round(5/1000 × 44100 / 2) = 110` samples each side. The ramp is **centred** on the
step, so the swap still happens where the plan says it does.

**Final normalisation.** `render.py:198-205`:

```
target  = 10 ** (OUTPUT_PEAK_DBFS / 20)      = 10 ** (−1/20) = 0.8913
gain    = target / peak_before
```

Every one of the nine WAVs in `outputs/mixes/` reports
`output_dbfs = -1.0` in `outputs/qa/alignment.csv` and `alignment_llm.csv`.

**The alignment check** (`check_alignment`, `render.py:401`) runs two independent methods:

- *Predicted* (`predict_drift`, `render.py:377`) — purely from the downbeat grid. Take
  `length_bars + 1` downbeats from each track starting at its cue index, make each list
  relative to its own first downbeat, divide the incoming one by the stretch ratio, and
  subtract. No audio is involved.
- *Measured* (`measure_offset_and_drift`, `render.py:298`) — from the rendered audio.
  Both raw drum stems are turned into 1 kHz loudness envelopes (`drum_envelope`,
  `render.py:236`), then `best_lag` (`render.py:259`) cross-correlates them over the first
  8 bars and again over the last 8 bars. `offset` is the first-half lag; `drift` is
  second-half minus first-half.

The verdict logic (`render.py:435-468`):

| Condition | Verdict |
|---|---|
| no measurable drift (correlation < `MIN_CORRELATION` = 0.25, or the peak sits on the edge of the search) | `CHECK BY EAR` |
| predicted and measured differ by more than `ALIGNMENT_DISAGREE_MS` (10 ms) | `CHECK BY EAR` |
| worst half > `ALIGNMENT_FAIL_MS` (25 ms) | `FAIL` |
| worst half > `ALIGNMENT_WARN_MS` (10 ms) | `WARN` |
| otherwise | `PASS` |

### The naive comparison

`scripts/render_naive.py:31` renders the same cue points and the **same stretch ratio**,
but from the **full mix** rather than the stems, with a plain equal-gain linear crossfade
and **no** LUFS matching. Keeping the stretch is deliberate (docstring, `render_naive.py:9`):
without it the comparison would only prove that beatmatching works. Holding tempo constant
isolates the two things actually being tested — stem envelopes and loudness matching.

## M1.5 Design decisions and why

| Decision | Where | Why, and the evidence |
|---|---|---|
| **Region-only separation** (`REGION_SECONDS = 120`) | `config.py:32`, `separate.needed_regions` | The honest saving on this track set is only 18% (678.4 s vs 823.7 s of audio — `PROJECT_LOG.txt` STAGE 9). The real reason, written in the same stage, is that cost now scales with **transition length, not track length**: a 2-minute region costs the same whether the track is 3 minutes or 10, so the worst case is bounded. |
| **`shifts=0`** | `separate.py:259` | `apply_model` defaults to `shifts=1`, which applies a *random* time shift and averages, so the same input gives different stems each run. STAGE 9 records the smoke test: a forced re-run gave **identical bytes**. This is what makes "same plan ⇒ same output" testable (`tests/test_render.py:133`). |
| **Stems stored as 32-bit float** | `audio_io.save_wav` default, `audio_io.py:73-76` | STAGE 9 measured peak levels per stem: t02 head drums 1.218, bass 1.024; t04 other 1.116, vocals 0.897. **Nine measured values are above 1.0**, every one of which 16-bit would have clipped on the way to disk. Cost: ~957 MB of cache. |
| **Separate whole track when head and tail overlap** | `separate.needed_regions`, `separate.py:81-85` | Otherwise t04's two regions would cover the same audio twice — more CPU for less coverage. |
| **Content hash in the cache key** | `separate.cache_dir`, `separate.py:117` | STAGE 5 records the earlier bug: the cache name used only the file *name*, so an edited file silently reused stale results. |
| **`high_quality=False` for time stretch** | `config.py:90` | STAGE 11 measured pedalboard's default R3 engine with a synthetic click track: it stretches **0.12% further than asked** (−2.226 ms per bar, ≈36 ms over 16 bars). `high_quality=False` (R2) measured +0.003%. A control run at `stretch_factor=1.0` gave exactly 0.000 ms/bar, proving it is the engine and not the measurement. At the ~1.5% stretches used here the audible difference is negligible, so timing wins. |
| **`RAMP_MS = 5.0`** | `config.py:82` | An instant step is a discontinuity in the waveform and clicks. One beat at 128 BPM is 469 ms, so 5 ms is about 1% of a beat — still instant to the ear. `tests/test_render.py:176` asserts the largest sample-to-sample gain change is under 0.02, where a raw step would be 1.0. |
| **Sum in float32, normalise once at the end** | `render.py:154`, `render.py:198` | float32 has no clipping point, so no intermediate stage can clip however hot it gets. STAGE 11 notes the worst theoretical case was +16.6 dBFS on t02→t04; the measured peak before normalising was 1.2328 (`outputs/qa/alignment.csv`). |
| **Output written as 16-bit PCM** | `render.py:224` | The mix is a deliverable to listen to, and it has already been normalised to −1 dBFS, so there is nothing above full scale left to preserve. |
| **Measure alignment on the RAW drums, not the finished mix** | `render.py:178`, `render.py:411-416` | STAGE 11 mistake #1: correlating the finished mix returned exactly 120 ms (the edge of the search window) for every pair, because the crossfade ramps dominate the loudness envelope. |
| **Correlate half-transitions, not single bars** | `render.best_lag` docstring, `render.py:265-271` | STAGE 11 mistake #2: one bar holds only four kicks, so the peak can settle on the wrong one. Proof recorded there — correlating t01's drums against **themselves** gave 0.0 ms on every bar except bar 12, which gave −97.9 ms. |
| **Zero-pad before correlating** | `render.py:280` | STAGE 11 mistake #3: the first half could never be measured because the search wanted to look 120 ms before sample 0. |
| **Decimate the envelope to 1 kHz** | `ENVELOPE_RATE`, `render.py:233` | The suite took 5.5 minutes; `np.correlate` was running 10 000 lags against 660 000 samples. The envelope is already smoothed over 10 ms, so it holds no finer detail; 1 kHz still resolves 1 ms against 10/25 ms thresholds. Suite dropped to 3.5 minutes and **the alignment numbers were unchanged** (STAGE 11). |
| **Render a failing pair anyway, with a loud warning** | `render_plan.py:116-119` | STAGE 11: "I want to be able to HEAR a bad one, not have the tool quietly refuse." |

## M1.6 Tests

| File | Tests | What the most important ones prove |
|---|---|---|
| `tests/test_separate.py` | 22 | Region logic without ever running Demucs: `test_t01_regions_do_not_overlap_despite_only_a_small_gap` (line 62) and `test_short_track_in_both_roles_becomes_one_full_region` (line 70) pin down the exact t01/t04 behaviour. `test_regions_never_cover_the_same_audio_twice` (line 76) is the invariant. `test_cache_dir_changes_with_content_model_and_region` (line 118) proves the cache key really discriminates. Lines 149–203 cover `audio_io`: `test_load_wav_reads_only_the_requested_span` (line 149) is the one that matters for CPU cost. |
| `tests/test_render.py` | 25 | The three headline ones are `test_output_peak_is_at_or_below_minus_one_dbfs` (line 113), `test_output_length_matches_the_plan` (line 122) and `test_the_same_plan_renders_byte_identically_twice` (line 133, SHA-1 of the file bytes). `test_summing_hot_stems_does_not_clip_before_normalising` (line 162) feeds stems peaking at 1.2 — the real measured value — and checks the output still lands under −1 dBFS. `test_an_instant_step_is_ramped_not_jumped` (line 176) and `test_the_step_still_happens_where_the_plan_says` (line 193) are the click-prevention pair. `test_a_known_offset_is_recovered` (line 258) shifts a synthetic kick track 20 ms and requires the measurement to say +20 ms; `test_a_wrong_tempo_shows_up_as_drift` (line 274) and `test_a_constant_offset_is_not_reported_as_drift` (line 266) prove the two faults are told apart; `test_silence_gives_no_answer_rather_than_a_wrong_one` (line 283) proves the check refuses rather than invents. |

Demucs is never run in the suite (docstring, `tests/test_separate.py` STAGE 9 note) and the
renderer tests build a tiny fake stem cache in a temp folder
(`make_stem_cache`, `tests/test_render.py:47`), so the whole suite runs without touching the
957 MB of real stems.

## M1.7 Evidence on disk

- `data/cache/stems/` — 5 region folders, 4 stem WAVs + `meta.json` each (20 WAVs, 5 JSONs).
- `outputs/mixes/` — 9 WAVs. Verified with `soundfile.info`: all 44 100 Hz, 2 channels,
  `PCM_16`; durations 59.989–60.956 s.
- `outputs/qa/alignment.csv` — 3 rows (baseline), every one `output_dbfs = -1.0`.
- `outputs/qa/alignment_llm.csv` — 3 rows (LLM), every one `output_dbfs = -1.0`.
- `logs/separate_all.log` — the real separation run.

The measured alignment results, straight from `outputs/qa/alignment.csv`:

| Pair | ratio | predicted drift | measured drift | offset | confidence | verdict |
|---|---|---|---|---|---|---|
| t01→t02 | 1.000254 | −7.62 ms | −5.0 ms | +21.0 ms | 0.824 / 0.545 | **WARN** |
| t02→t04 | 1.016085 | +17.49 ms | (none) | +8.0 ms | 0.461 / −0.024 | **CHECK BY EAR** |
| t04→t01 | 0.984411 | +15.08 ms | (none) | −10.0 ms | 0.415 / 0.225 | **CHECK BY EAR** |

t01→t02 is the one pair where both methods worked and they agree to 2.62 ms. Its WARN comes
from the **+21 ms constant offset**, not from drift — the two cue downbeats are not on
exactly the same musical instant, because Beat This writes times on a 20 ms grid so each cue
is up to 10 ms out.

## M1.8 Limitations

1. **Only the transition regions are separated.** A plan that asks for audio outside a
   separated region cannot be rendered at all (`find_stem_region` raises at `render.py:54`).
2. **A span may not straddle two regions.** The renderer reads one region's files, so t01's
   6.4 s gap between head and tail is a hard wall. This caused a real crash during the LLM
   work (see M3.8).
3. **Separation is not lossless.** STAGE 9: the four stems summed back to the original with
   a residual only 31.7 dB below it. htdemucs is not trained to sum exactly to the mix.
4. **Two of three pairs cannot have their alignment measured automatically.** The drum
   patterns correlate too weakly (0.46/−0.02 and 0.42/0.23 against a 0.25 threshold).
5. **A constant +21 ms cue offset remains on t01→t02**, caused by the 20 ms beat grid. Fixing
   it would need sub-grid cue refinement, which is not in v0.
6. **Nothing has been listened to.** `PROJECT_LOG.txt` "WHERE THINGS STAND NOW" states this
   plainly: every judgement in the project is from numbers.
7. **`measure_drift` (`render.py:328`) is dead code** — the earlier bar-by-bar method,
   superseded by `measure_offset_and_drift` and never called.
8. The alignment check's own docstring admits the honest limit (`render.py:342-344`): two
   different drum patterns can line up on the wrong hit, which is exactly why the predicted
   and measured numbers are compared instead of either being trusted alone.

---

# M2 — Analysis and the feature summary

## M2.1 Purpose

The planner cannot listen. It needs the music turned into numbers it can reason about:
where the bars are, how fast the track is, what key it is in, which bars are loud, which
bars have singing, and which bars have a bassline. This milestone measures all of that and
writes one JSON file per track with **one row per bar**, so a decision like "enter at bar
16, because that is where the bass starts" can be made from a table instead of from audio.

## M2.2 Data flow

| Stage | In | Out |
|---|---|---|
| Beats | `data/tracks_wav/SongN.wav` | `data/cache/features/<track>/beats_<backend>_<model>_v2_<hash>.json` — `{"beats": [...], "downbeats": [...]}` in seconds |
| Key | the WAV, over the widest separated span | part of the feature summary |
| Energy / vocal / bass per bar | the WAV (energy) + the cached stems (vocal, bass) | part of the feature summary |
| Sections | the downbeat list + the per-bar energy and bass flags | part of the feature summary |
| **Summary** | all of the above | `outputs/features/t01.json`, `t02.json`, `t04.json` |

The beat caches on disk right now, one folder per track under `data/cache/features/`:
four JSON files each for t01–t04 (`beat_this` final0/final1/final2 plus `librosa`), and an
older `synthetic_124bpm` folder from the week-1 smoke test.

One thing to be careful about in the presentation: **`config.FEATURES_DIR` is
`data/cache/features/` (the beat cache), but `scripts/make_features.py:27` defines its own
`FEATURES_DIR = ROOT/"outputs"/"features"` (the summaries).** Same name, two different
folders (Discrepancy **D2**).

## M2.3 Code map

| File:line | Function | What it does |
|---|---|---|
| `src/djmix/analyze/beats.py:31` | `get_beats` | The single entry point. Cache hit → load JSON; miss → run the backend, save JSON. Returns `(beats, downbeats)` as seconds. |
| `src/djmix/analyze/beats.py:73` | `require_wav` | Raises a readable error for anything that is not `.wav`. |
| `src/djmix/analyze/beats.py:90` | `cache_path` | Cache file name = backend + model + wrapper version + content hash. |
| `src/djmix/analyze/beats.py:100` | `file_sha1` | SHA-1 of a file's bytes, read in 1 MB chunks. Also used by `separate.cache_dir`. |
| `src/djmix/analyze/beats.py:109` | `_beats_with_beat_this` | Runs the Beat This neural network, `dbn=False` (the DBN option needs madmom). |
| `src/djmix/analyze/beats.py:122` | `_beats_with_librosa` | The fallback: `librosa.beat.beat_track` for beats. |
| `src/djmix/analyze/beats.py:133` | `estimate_downbeats` | librosa only — take every 4th beat, starting at the offset (0–3) with the most kick/bass energy. |
| `src/djmix/analyze/beats.py:147` | `low_frequency_energy_at` | Energy below 150 Hz at given times. |
| `src/djmix/analyze/beats.py:171` | `tempo_bpm` | Tempo from the median of **8-beat** spans, not single intervals. |
| `src/djmix/analyze/beats.py:189` | `qa_beats` | Automatic PASS/REVIEW checks: two tempo estimates agreeing, the 4-beats-per-bar histogram, bar-length steadiness, half/double detection. |
| `src/djmix/analyze/key.py:38` | `camelot_code` | `("C","major") → "8B"`. |
| `src/djmix/analyze/key.py:45` | `parse_camelot` | `"8B" → (8, "B")`, with readable errors. |
| `src/djmix/analyze/key.py:62` | `clash_score` | Hour distance round the wheel + 1 if the modes differ. |
| `src/djmix/analyze/key.py:95` | `estimate_key` | Load a span → mono → resample to 22.05 kHz → `chroma_cqt` → average → match. |
| `src/djmix/analyze/key.py:112` | `key_from_chroma` | Correlate a 12-number chroma against all 24 rotated profiles; return the winner plus the gap to the runner-up. |
| `src/djmix/analyze/key.py:146` | `are_relatives` | Same Camelot number, different letter (9A vs 9B) — the same seven notes. |
| `src/djmix/analyze/key.py:158` | `are_parallels` | Same tonic, different mode (E major vs E minor) — three of seven notes differ. |
| `src/djmix/analyze/energy.py:26` | `rms_dbfs` | RMS of some samples in dBFS; digital silence returns −120.0. |
| `src/djmix/analyze/energy.py:37` | `bar_spans` | Downbeat list → `(bar_index, start_s, end_s)` for every **complete** bar inside a region. |
| `src/djmix/analyze/energy.py:57` | `levels_per_bar` | One dBFS level per bar; `audio_start_s` corrects for stem files starting partway into a track. |
| `src/djmix/analyze/energy.py:79` / `:84` | `vocal_activity` / `bass_activity` | Level vs the threshold in config. |
| `src/djmix/analyze/energy.py:89` | `active_spans` | Groups consecutive active bars into `(start_s, end_s)` runs, for reporting. |
| `src/djmix/analyze/structure.py:17` | `fixed_16bar_blocks` | Fixed 16-bar blocks from the first downbeat; a short final block is marked `complete: false`. |
| `src/djmix/analyze/structure.py:60` | `detect_boundaries` | Energy jump >= 3 dB **or** bass start/stop, snapped to the 8-bar grid, nearby candidates merged. |
| `scripts/make_features.py:35` | `features_for_region` | Builds the per-bar table for one separated region. |
| `scripts/make_features.py:81` | `features_for_track` | Assembles the whole summary: key, thresholds, limitations, regions. |
| `scripts/check_keys.py:46` | `classify` | EXACT / RELATIVE / PARALLEL ERROR / WRONG against `data/key_reference.csv`. |
| `scripts/beat_qa.py:48` | `run_one` | Runs one backend on one track and applies `qa_beats`. |

## M2.4 How it works, step by step

### Beats and downbeats

Beat This is a neural network that takes a whole track and outputs beat times and downbeat
times (`_beats_with_beat_this`, `beats.py:109`). It is run with `dbn=False` because the DBN
post-processing option requires madmom, which this project deliberately does not install
(`CLAUDE.md`). Results are cached as JSON keyed on the audio's content hash
(`cache_path`, `beats.py:90`).

**Why tempo is measured over 8 beats, not 1.** `tempo_bpm` (`beats.py:171`):

```
span_durations = times[span:] - times[:-span]          # span = 8 beats
bpm = 60 * beats_per_step * span / median(span_durations)
```

The docstring (`beats.py:174-181`) gives the reason with numbers: Beat This writes times on
a 20 ms grid (50 frames per second). At 128 BPM one beat is 23.4 frames, so single intervals
are stored as 23 or 24 frames, and the median (23 frames = 0.46 s) reads as **130.4 BPM —
1.9% too fast**. Measuring across 8 beats divides that rounding error by 8. STAGE 5 of
`PROJECT_LOG.txt` records this as a real bug found on real tracks: every song showed exactly
130.43 BPM before the fix.

**`qa_beats`** (`beats.py:189`) is the automatic sanity check. It computes the tempo two
ways — from beat spacing and from bar spacing — and flags a REVIEW when they disagree by
more than 2%, when fewer than 95% of bars contain exactly 4 beats, when the tempo is more
than 3% from the human guess in `tracks.csv`, or when it looks like half or double speed.
The results are in `outputs/qa/beat_qa.csv`:

| Track | backend/model | BPM (beats) | BPM (bars) | 4-beat bars | verdict |
|---|---|---|---|---|---|
| t01 | beat_this final0 | 127.66 | 127.66 | 0.974 | PASS |
| t02 | beat_this final0 | 127.66 | 127.66 | 0.990 | PASS |
| t03 | beat_this final0 | 128.34 | **255.32** | 0.347 | REVIEW |
| t04 | beat_this final0 | 126.32 | 126.32 | 0.757 | REVIEW |
| t04 | librosa | 126.05 | 126.05 | 1.000 | PASS |

t03's bar tempo is double its beat tempo — the whole bar grid is wrong, which is why t03 is
excluded from v0 (`config.V0_PAIRS`, `config.py:36`). t04's two tempos agree exactly, so its
beat grid is right and only some bars have a dropped or extra beat — a milder fault, carried
forward deliberately (STAGE 8).

librosa's PASS is **not** evidence: `estimate_downbeats` (`beats.py:133`) *defines*
downbeats as every 4th beat, so the "4 beats per bar" check can never fail for it.
`notes/SPIKE_NOTES.md:232` says this explicitly.

### Key detection

`estimate_key` (`key.py:95`) → `key_from_chroma` (`key.py:112`):

1. Load the span, mix to mono, resample to 22.05 kHz (full bandwidth is not needed and
   22.05 kHz is much faster).
2. `librosa.feature.chroma_cqt` gives, for every short frame, how much of each of the 12
   pitch classes is present. Average over the whole span → one 12-number vector.
3. **Krumhansl–Kessler profiles** (`key.py:23-26`) are two 12-number patterns, measured by
   experiment, saying how strongly listeners feel each pitch class "belongs" in a major key
   and in a minor key. Rotating each profile to all 12 possible tonics gives 24 candidates.
4. Score each candidate by the **Pearson correlation** between the measured chroma and the
   rotated profile (`np.corrcoef`, `key.py:124`). Highest wins.
5. **Confidence is the gap to the runner-up**, not the winner's own correlation
   (`key.py:141`). A track can match C major at 0.85 and A minor at 0.84 — a high score, but
   nearly a coin toss. The gap says that.

**Camelot distance.** `clash_score` (`key.py:62`):

```
difference    = |hour_a - hour_b|
hour_distance = min(difference, 12 - difference)      # the short way round the wheel: 0..6
mode_penalty  = 0 if letters match else 1
clash         = hour_distance + mode_penalty          # 0..7
```

Examples from the docstring: `8A vs 8A = 0`; `8A vs 8B = 0 + 1 = 1` (relative major/minor,
the same notes); `8A vs 9A = 1 + 0 = 1` (one step round the wheel); `8A vs 2A = 6 + 0 = 6`
(opposite side of the wheel, a semitone clash in practice). The three DJ-compatible cases all
come out 0 or 1, so `keys_are_compatible` (`key.py:90`) is simply `clash <= 1`.

### Per-bar features

`bar_spans` (`energy.py:37`) turns the downbeat list into `(bar_index, start_s, end_s)` for
every bar that lies **fully** inside the separated region, so a summary never describes audio
that was not analysed. `bar_index` keeps counting from the track's first downbeat, not from
the first bar in the region, so a bar index in the summary is the same number as a downbeat
index in a plan — which is what makes the LLM prompt work.

`levels_per_bar` (`energy.py:57`) computes RMS in dBFS per bar. The `audio_start_s`
parameter is essential: a stem file's first sample is at the region start, so without it
every bar would be read from the wrong place.

Activity is blunt on purpose (`energy.py:15-17`): a stem is "active" in a bar when its level
is above a threshold. Both thresholds are −40 dBFS (`config.py:104-105`), set from the
measured stems — t04's vocal hook sits well above it, its instrumental stretches well below.

### Sections, two ways

**The fallback: fixed 16-bar blocks** (`fixed_16bar_blocks`, `structure.py:17`). The module
docstring is unusually honest about what this is (`structure.py:8-10`): "a real limitation,
not a detector". It assumes what house almost always does — phrases of 16 bars from the
first downbeat. It will be right about phrase *length* and wrong about where any particular
section actually begins. A final block that ran out of downbeats is marked
`complete: false`.

**The detector** (`detect_boundaries`, `structure.py:60`). A bar is a candidate boundary when
either:

- `|energy[i] - energy[i-1]| >= SECTION_ENERGY_JUMP_DB` (3.0 dB), or
- `bass_active[i] != bass_active[i-1]` (the bassline started or stopped),

then the candidate bar is **snapped to the 8-bar grid** measured from the region's first bar:

```
offset         = bar - first_bar
snapped_offset = round(offset / 8) * 8
snapped_bar    = first_bar + snapped_offset
```

Two candidates that snap to the same bar collapse into one, keeping the bigger energy
change and merging the reason labels alphabetically (`_merge_reasons`, `structure.py:138`).

## M2.5 Design decisions and why

| Decision | Where | Why, and the evidence |
|---|---|---|
| **Beat This as the default, librosa as fallback** | `config.BEAT_BACKEND`, `config.py:22` | STAGE 4: madmom could not be installed without the Visual Studio C++ build tools, which the project refuses to install. Beat This needs no compiler and gives downbeats directly. |
| **`dbn=False`** | `beats.py:117` | The DBN post-processing option needs madmom. |
| **Tempo over 8 beats** | `tempo_bpm`, `beats.py:171` | Measured: single-interval median read 130.43 BPM for every track (STAGE 5). |
| **Content-hash cache keys** | `cache_path`, `beats.py:90` | The earlier name-only cache silently reused results for edited files (STAGE 5). |
| **msaf dropped; fixed 16-bar blocks instead** | `structure.py:3`, `CLAUDE.md` | `outputs/qa/msaf_qa.csv`, 6 rows: the fraction of msaf boundaries landing on the 16-bar grid was 0.0, 0.0, 0.2, 0.222, 0.2 and 0.083 against a **chance baseline of 0.1875**. No clear improvement over chance. `scripts/msaf_qa.py` is kept in the repo as the evidence. |
| **Confidence = gap to the runner-up** | `key.py:141` | In all three tracks the runner-up is exactly the relative minor — the classic weakness of chroma methods. The gap reports that honestly: 0.2102 / 0.1715 / 0.1096. |
| **Relative major/minor counts as correct; parallel does not** | `scripts/check_keys.py:8-16`, `key.are_relatives` / `are_parallels` | Relatives (9A/9B) contain exactly the same seven notes, so chroma genuinely cannot separate them — the evidence is identical. Parallels (E major / E minor) differ in three of seven notes, so the detector had what it needed. Scoring them the same would hide the only real error in the set. |
| **Key detected but NOT enforced** | `rules.yaml:77` `enforce_key_clash: false` | Measured in STAGE 15 (table in M2.7): one wrong key flips the compatibility verdict on **2 of the 3 pairs, in both directions**. A rule acting on these numbers would reject a good mix and accept a bad one. |
| **Both section methods reported, not one** | `make_features.py:74-77` | The fixed grid is never wrong about phrase length; the detector is a guess about where a section starts. Dropping the fallback would trade something reliable for something unchecked. |
| **Activity thresholds at −40 dBFS** | `config.py:104-105` | Set from the measured stems, not guessed: t04's vocal hook sits well above, its instrumental stretches well below. |
| **Key measured over the widest separated span** | `make_features.py:91` | More audio gives a steadier chroma average. |
| **Features cover only the separated regions** | `make_features.py:6` | Vocal and bass activity come from the stems, and the stems only exist there. |

## M2.6 Tests

| File | Tests | What the most important ones prove |
|---|---|---|
| `tests/test_analyze.py` | 56 | Keys (lines 21–127): `test_every_tonic_is_recovered` (line 42) feeds a perfect rotated profile for all 12 tonics; `test_confidence_is_the_gap_to_the_runner_up` (line 49) pins the definition; `test_a_flat_chroma_raises_rather_than_guessing` (line 57) proves it refuses when there is no key. Camelot (lines 69–127): `test_the_wheel_wraps_around` (line 91) and `test_the_opposite_side_of_the_wheel_is_the_worst_case` (line 97) pin the formula. Energy (lines 129–200): `test_halving_the_amplitude_drops_six_db` (line 137) is the dBFS definition; `test_levels_per_bar_respects_where_the_audio_starts` (line 169) is the stem-offset bug guard. Structure (lines 203–253 and 312–418): `test_a_boundary_is_snapped_to_the_eight_bar_grid` (line 353), `test_a_change_at_bar_20_snaps_up_to_24` (line 361), `test_a_small_energy_wobble_is_ignored` (line 345), `test_bar_indices_are_kept_from_the_original_grid` (line 388). Key verification (lines 256–309): `test_the_t02_error_is_a_parallel_not_a_relative` (line 274) and `test_the_published_keys_change_two_of_the_three_pair_verdicts` (line 290) encode the measured finding as a test. |
| `tests/test_beats.py` | 14 | `test_qa_tempo_is_not_biased_by_20ms_time_grid` (line 198) is the one that proves the 8-beat fix. `test_qa_double_tempo_is_flagged` (line 174) and `test_qa_missing_beat_in_one_bar_needs_review` (line 181) prove the QA can actually fail. `test_second_call_uses_cache_and_force_recomputes` (line 69) proves the cache. `test_non_wav_input_gives_clear_error` (line 131) proves the WAV-only rule. |

All 20 of the STAGE 15 boundary/key tests are **synthetic** — no audio, so they run in
milliseconds and assert exact bar numbers.

## M2.7 Evidence on disk

- `outputs/features/t01.json`, `t02.json`, `t04.json` — the bar-indexed summaries.
- `data/cache/features/<track>/beats_*.json` — 16 beat caches (4 tracks x 4 backend/model).
- `outputs/qa/beat_qa.csv` — 12 rows, every track x backend.
- `outputs/qa/beat_qa_details.json`, `outputs/qa/listen_timestamps.txt` — the listening plan.
- `outputs/qa/msaf_qa.csv` — the 6 rows that justify dropping msaf.
- `outputs/checks/*_clicks.wav` — 18 click-track overlays (loud click = downbeat).
- `data/key_reference.csv` — the published keys with sources named.

Read straight out of the three summaries:

| Track | BPM (coarse) | Key detected | Confidence | Regions | Bars |
|---|---|---|---|---|---|
| t01 | 127.660 | G major (9B) | 0.2102 | 0–120 s, 126.4–246.4 s | 50 + 62 |
| t02 | 127.660 | E major (12B) | 0.1715 | 0–120 s, 258.9–378.9 s | 63 + 60 |
| t04 | 126.316 | E major (12B) | 0.1096 | 0–198.4 s | 115 |

Key verification, from `scripts/check_keys.py` against `data/key_reference.csv`:

| Track | Detected | Published | Sources | Verdict |
|---|---|---|---|---|
| t01 | G major 9B | G major 9B (E minor 9A also listed) | 2 | **EXACT** |
| t02 | E major 12B | **E minor 9A** | 1 | **PARALLEL ERROR** |
| t04 | E major 12B | E major 12B | 2 | **EXACT** |

The clash table both ways — this is the number that justifies `enforce_key_clash: false`:

| Pair | Detected | clash | ok? | Published | clash | ok? | agree? |
|---|---|---|---|---|---|---|---|
| t01→t02 | 9B→12B | 3 | no | 9B→9A | 1 | **yes** | **NO** |
| t02→t04 | 12B→12B | **0** | **yes** | 9A→12B | 4 | no | **NO** |
| t04→t01 | 12B→9B | 3 | no | 12B→9B | 3 | no | yes |

Vocal and bass spans, read out of the summaries (these are what the LLM later used):

- **t02, region 0–120 s:** vocal spans `[[0.12, 2.0]]`; **bass span `[[30.14, 118.26]]`**.
  The bassline does not start until 30.14 s, which is track downbeat #16.
- **t04, full region:** vocal spans `[[53.68, 57.48], [61.28, 65.10], [76.54, 114.62],
  [124.14, 127.96]]` — the main 76.5–114.6 s run is the sampled hook, which matches what
  STAGE 12 expected (about 62–115 s).
- **t02, region 0–120 s, detected boundaries:** `bar 16 (bass+energy)` at 30.1 s and
  `bar 48 (energy)`. The detector and the bass-span measurement find the same instant two
  different ways.

## M2.8 Limitations

1. **Beats and downbeats come from the full-mix WAV, not from the separated region**
   (`CLAUDE.md`, deliberate v0 limitation).
2. **t04's downbeats are REVIEW, not PASS** — 76% of bars have 4 beats with `final0`
   (`outputs/qa/beat_qa.csv`). Measured directly from its cached downbeat list: the median
   bar is 1.90 s, but 26 of 115 gaps are more than 10% off it (15 gaps of 0.96 s, 9 of
   0.94 s, one of 0.22 s), concentrated at indices 0–23 and 71–85. This is exactly why the
   stable-downbeat rule pushes t04's incoming cue to index 24.
3. **t03 is excluded entirely** — its bar tempo reads 255.32 against a beat tempo of 128.34.
4. **t02's key is wrong** (parallel major), and its published reference rests on a **single
   source**, so one third of the ground truth is itself uncertain.
5. **"67% accuracy" is two correct answers out of three.** Not a rate worth quoting alone.
6. **The detected boundaries have never been checked against human annotations**, so there
   is no precision or recall for them — only the one confirmed case of t02 bar 16. The output
   rate varies from 2 boundaries in 63 bars (t02) to 14 in 115 (t04), which is close to just
   reporting the 8-bar snap grid back; nothing here separates "busy track" from "detector
   firing too often" (`make_features.py:117-119` says so in the output file itself).
7. **Key is detected but used by nothing.** No planner reads it; `plan["outgoing"]["key"]` is
   `null` in every plan on disk.
8. **The energy/vocal/bass thresholds are a single global number**, not adapted per track.

---

# M3 — The LLM planner

## M3.1 Purpose

The baseline planner always does the same thing: mix out of the last stable 16 bars and
into the first stable bars. That is predictable but musically blind — on t01→t02 it swapped
the bass to a track whose bassline had not started yet, leaving a measured 15-second hole.
This milestone asks a language model to make the *musical* choices instead: which downbeat
to leave from, which to come in on, how long the transition should be, where the bass hands
over and where the vocals hand over. Crucially the model does **not** write the plan file.
It returns six small fields, and deterministic code expands those into the full plan.

## M3.2 Data flow

```
outputs/features/t01.json + outputs/features/t02.json        (the per-bar summaries from M2)
rules.yaml                                                   (the rules, as JSON in the prompt)
candidate_cue_indices()                                      (the only cue indices that are usable)
        │
        ▼  one OpenAI Responses API call, strict JSON schema
{"outgoing_cue_downbeat": 66, "incoming_cue_downbeat": 16, "length_bars": 16,
 "bass_swap_bar": 0, "vocal_handover_bar": 0, "rationale": "..."}
        │
        ▼  expand_decision()  — deterministic, reuses the baseline's own functions
plans/llm/t01_to_t02.json
        │
        ▼  validate() + available_audio_errors()
   valid ──► done            invalid ──► send the error messages back, retry (max 3)
                                     └──► after 3 failures: the baseline plan, fallback: true
        │
        ▼
outputs/qa/llm_log.csv        (one row per API call: model, latency, tokens, cost, outcome)
```

| | |
|---|---|
| In | `outputs/features/*.json`, `rules.yaml`, the cached downbeats, `data/tracks.csv` |
| Out | `plans/llm/t01_to_t02.json`, `t02_to_t04.json`, `t04_to_t01.json` |
| Log | `outputs/qa/llm_log.csv` |
| Secret | `OPENAI_API_KEY`, read from `.env` via `python-dotenv` and passed straight into the SDK. Never printed, logged or copied (`llm.py:20-23`, `llm.py:131-140`). |

## M3.3 Code map

| File:line | Function / constant | What it does |
|---|---|---|
| `src/djmix/llm.py:34` | `DECISION_SCHEMA` | The JSON schema the model must answer with: 5 integers + 1 string, `additionalProperties: false`. |
| `src/djmix/llm.py:70` | `SYSTEM_PROMPT` | The instructions, including the explicit bass-hole warning. |
| `src/djmix/llm.py:96` | `LLMUnavailable` | Raised when the LLM cannot be used at all (no key, no SDK). |
| `src/djmix/llm.py:100` | `load_environment` | `load_dotenv(ROOT/".env")`. Never reads or returns the contents. |
| `src/djmix/llm.py:109` | `llm_enabled` | True only if `LLM_ENABLED` is not off **and** a non-blank key exists. |
| `src/djmix/llm.py:125` | `model_name` | `OPENAI_MODEL` from `.env`, else `config.LLM_MODEL`. |
| `src/djmix/llm.py:131` | `_client` | Builds the OpenAI client; the key goes from the environment straight into the SDK. |
| `src/djmix/llm.py:143` | `estimate_cost_usd` | Rough cost from the hand-entered prices in config; `None` for an unknown model. |
| `src/djmix/llm.py:156` | `ask_for_decision` | **One** API call. Returns `(decision, call record)`. Raises on any API problem. |
| `src/djmix/llm.py:212` | `_extract_text` | Pulls the JSON text out of a Responses API result, walking output items if `output_text` is absent. |
| `src/djmix/planners/llm_planner.py:28` | `envelopes_from_decision` | Builds the eight gain envelopes from `bass_swap_bar` and `vocal_handover_bar`. |
| `src/djmix/planners/llm_planner.py:55` | `candidate_cue_indices` | The downbeat indices that are both on a steady part of the grid **and** inside one separated stem region. |
| `src/djmix/planners/llm_planner.py:90` | `build_prompt` | Assembles both feature summaries, the rules and the candidate lists into the user message. |
| `src/djmix/planners/llm_planner.py:155` | `expand_decision` | Turns the six fields into a full plan: tempo fit, gap check, envelopes, LUFS matching. Deterministic. |
| `src/djmix/planners/llm_planner.py:284` | `plan_with_llm` | The retry loop. Returns `(plan, attempts)`; the plan is always usable. |
| `src/djmix/planners/llm_planner.py:365` | `available_audio_errors` | Adds the "this span is not inside one separated region" error, which is not a musical rule. |
| `src/djmix/planners/llm_planner.py:381` | `_fallback` | Builds the baseline plan and marks `fallback: true` with the reason. |
| `scripts/plan_llm.py:40` | `load_features` | Reads `outputs/features/<track>.json`, or exits telling you to run `make_features.py`. |
| `scripts/plan_llm.py:51` | `main` | Runs every pair, prints each attempt, writes `plans/llm/*.json` and `llm_log.csv`. |

## M3.4 How it works, step by step

### 1. Narrow the choices before asking

`candidate_cue_indices` (`llm_planner.py:55`) walks every downbeat index and keeps it only
if **both** conditions hold:

- the run of bars around it is regular — every gap within `STABLE_BAR_TOLERANCE` (10%) of
  the median bar (`llm_planner.py:74`), the same rule the baseline uses; and
- the audio it would need (`cue − 8 bars` … `cue + 16 bars` for an outgoing track, or
  `cue` … `cue + 24 bars` for an incoming one) sits inside **one** separated stem region
  (`llm_planner.py:83`).

The docstring says why: "Giving the model only usable indices means it cannot waste an
attempt on a cue that was never renderable."

### 2. Build the prompt

`build_prompt` (`llm_planner.py:90`) sends, for each track: artist and title, BPM, key and
Camelot code with an explicit `"key is NOT verified against published keys"` note, the
16-bar section list, and **one row per bar** with `bar`, `t` (seconds), `energy_dbfs`,
`vocal` (1/0) and `bass` (1/0). Then the rules read out of `rules.yaml`, then the two
candidate lists (capped at `MAX_CANDIDATES_SHOWN = 40`, `llm_planner.py:23`).

The system prompt (`llm.py:70`) contains the one hard-won instruction:

> THE BASS SWAP IS THE EASIEST THING TO GET WRONG. […] If the incoming track's bass is NOT
> yet playing at that bar, the mix is left with no low end at all until it starts. In one
> measured case this left a 52 dB hole lasting 15 seconds. Check the incoming track's
> bass_active flags and put bass_swap_bar at or after the bar where its bass actually
> starts.

### 3. Make the call

`ask_for_decision` (`llm.py:156`) calls `client.responses.create` with
`reasoning={"effort": "low"}`, `text={"format": {"type": "json_schema", …, "strict": True}}`
and `timeout=30`. **No temperature is sent at all**, because this model rejects it
(`tests/test_llm.py:91` asserts the key is absent from the call). Token counts come back on
`usage`, with reasoning tokens under `usage.output_tokens_details`.

### 4. Expand the decision into a plan

`expand_decision` (`llm_planner.py:155`) is ordinary code and always produces the same plan
for the same decision:

1. Check `length_bars` is one of 8/16/32, and that both handover bars are within
   `0 … length_bars` (`llm_planner.py:165-177`).
2. For each side: load the cached downbeats, check the cue index leaves enough bars on
   both sides, then fit the tempo over exactly that window with
   `refine_tempo_from_downbeats` (`tempo.py:62`).
3. Run the tempo-gap check on the fitted tempos; raise if it fails.
4. Build the plan dict, including an `llm_decision` block recording what the model asked
   for.
5. Build the envelopes from the decision (`envelopes_from_decision`, `llm_planner.py:28`).
6. Measure integrated LUFS over exactly the span each track plays and derive the two level
   gains — **the same two functions the baseline uses**, imported directly
   (`llm_planner.py:17-18`).

The envelopes differ from the baseline's only in where the two handovers sit:

```python
"bass":   [[0, 1.0], [swap, 1.0], [swap, 0.0], [length_bars, 0.0]]       # outgoing
"bass":   [[0, 0.0], [swap, 0.0], [swap, 1.0], [length_bars, 1.0]]       # incoming
"vocals": [[0, 1.0], [handover, 0.0], [length_bars, 0.0]]                # outgoing
"vocals": [[0, 0.0], [handover, 0.0], [length_bars, 1.0]]                # incoming
```

### 5. Validate, retry, or fall back

`plan_with_llm` (`llm_planner.py:284`):

| Situation | What happens |
|---|---|
| `llm_enabled()` is false | baseline plan, `fallback: true`, **no API call at all** |
| no usable cue candidates | baseline plan, `fallback: true` |
| `LLMUnavailable` (no SDK, no key) | baseline plan, `fallback: true` |
| any other exception (timeout, API error, bad JSON) | baseline plan, `fallback: true`, reason recorded |
| plan expands but `validate()` or `available_audio_errors()` returns errors | the error strings are appended to the next prompt verbatim and the model is asked again |
| 3 attempts all fail | baseline plan, `fallback: true`, reason `"3 attempts all failed validation"` |
| valid | the LLM plan, with `llm_attempts` recording which attempt succeeded |

The retry text is built in `ask_for_decision` (`llm.py:171-177`): the previous errors are
listed under `"YOUR PREVIOUS ANSWER WAS REJECTED"`, so the model is corrected rather than
asked to guess again.

## M3.5 Design decisions and why

| Decision | Where | Why, and the evidence |
|---|---|---|
| **A compact decision expanded by code, not a whole plan from the model** | `llm.py:3-12`, `expand_decision` | Gain envelopes are arithmetic. A model writing 8 envelopes by hand will eventually get one breakpoint wrong and be rejected for something with nothing to do with musical judgement. This way the model does the judgement and ordinary code does the part that must be exactly right. |
| **Only the candidate cue indices are offered** | `candidate_cue_indices`, `llm_planner.py:55` | Found the hard way: STAGE 14 records the model choosing downbeat 32 of t01 — not in the list — because it followed its own "prefer multiples of 16" habit. That span crossed t01's region gap and crashed the renderer. |
| **The stem-region check runs in the planner, not only in the renderer** | `available_audio_errors`, `llm_planner.py:365` | `validate.py` passed that plan, correctly: which audio happens to be separated is not a musical rule. Adding the check here turns a crash into a retryable error message. |
| **`reasoning_effort = "low"`** | `config.py:111` | A reasoning model at high effort would blow the 30 s timeout. Measured latencies were 7.79–14.04 s (`outputs/qa/llm_log.csv`). |
| **3 attempts, 30 s timeout** | `config.py:112-113` | Bounded cost and bounded wall time; after that the baseline is always available. |
| **No temperature sent** | `llm.py:180-188`, asserted by `tests/test_llm.py:91` | The model rejects the parameter. |
| **A kill switch separate from the key** | `llm_enabled`, `llm.py:109` | `LLM_ENABLED=false` means no call is made at all, not that the result is discarded — asserted by `test_the_switch_being_off_means_no_api_call_at_all` (`tests/test_llm.py:261`). A missing or blank key has the same effect, so a fresh checkout falls back instead of erroring. |
| **The key never leaves `.env`** | `llm.py:20-23`, `llm.py:131-140` | The log records the model name and token counts only. Nothing in the module writes the key anywhere. |
| **Cost is labelled an ESTIMATE everywhere** | `estimate_cost_usd`, `llm.py:143`; `plan_llm.py:115` | The prices in `config.LLM_PRICES_USD_PER_MTOK` are typed in by hand; the real figure is whatever OpenAI bills. An unknown model returns `None` rather than a wrong number (`tests/test_llm.py:113`). |
| **The failure mode goes in the prompt, not just in the rules** | `SYSTEM_PROMPT`, `llm.py:82-87` | The bass hole is not expressible as a gain rule — it depends on the incoming track's content. Telling the model about it, with the measured 52 dB figure, is what fixed it. |
| **Saved plan files are the reproducible record** | STAGE 14; `plans/llm/*.json` | The model has no temperature control, so re-running `plan_llm.py` may give different plans. Rendering a *given* plan is fully deterministic. |

## M3.6 Tests

`tests/test_llm.py` — **26 tests, no network at all**. A `FakeClient` (`tests/test_llm.py:62`)
returns queued answers or raises queued exceptions, and a `patched` fixture
(`tests/test_llm.py:119`) replaces `expand_decision`, `validate`, `make_baseline_plan` and
`candidate_cue_indices` so the retry loop can be tested without audio.

The ones that matter most:

| Test | Line | What it proves |
|---|---|---|
| `test_an_invalid_answer_is_retried_and_the_second_one_accepted` | 169 | A validator error becomes a retry, **and the second call carries the error text** (`"REJECTED" in calls[1]`). |
| `test_three_failures_fall_back_to_the_baseline` | 184 | After 3 failures the plan is the baseline with `fallback: true`, `attempted_planner: "llm"`. |
| `test_exactly_three_attempts_are_made_not_more` | 197 | Exactly 3 API calls, never a fourth. |
| `test_the_switch_being_off_means_no_api_call_at_all` | 261 | `client.responses.calls == []` — the kill switch stops the call, not just the result. |
| `test_a_timeout_falls_back_immediately` / `test_any_api_error_falls_back…` / `test_a_malformed_answer_falls_back` | 204 / 216 / 224 | Every failure mode ends in a usable plan rather than a crash. |
| `test_the_two_basses_never_overlap_wherever_the_swap_is` | 308 | For every swap bar 0…16, sampled every 0.01 bar, the two bass gains are never both above 0. |
| `test_the_vocals_never_overlap_wherever_the_handover_is` | 318 | The same for vocals. |
| `test_a_bass_swap_at_bar_zero_means_the_incoming_bass_is_there_from_the_start` | 301 | This is the regression test for the `gain_at` bar-0 bug (M3.8). |
| `test_the_prompt_warns_about_the_bass_hole` | 338 | The measured failure mode is actually in the instructions. |
| `test_the_decision_schema_asks_for_exactly_the_fields_the_planner_uses` | 330 | Schema and expander cannot drift apart. |

## M3.7 Evidence on disk

`outputs/qa/llm_log.csv` — the whole M3 run, three calls:

| pair | attempt | model | effort | latency | in tok | out tok | reasoning tok | est. cost | outcome |
|---|---|---|---|---|---|---|---|---|---|
| t01_to_t02 | 1 | gpt-5.6-luna | low | 14.04 s | 12450 | 1073 | 963 | $0.026292 | **valid** |
| t02_to_t04 | 1 | gpt-5.6-luna | low | 7.79 s | 12551 | 597 | 479 | $0.021659 | **valid** |
| t04_to_t01 | 1 | gpt-5.6-luna | low | 8.62 s | 12045 | 630 | 516 | $0.021356 | **valid** |

Total estimated **$0.0693**. Zero retries, zero fallbacks, every call well inside the 30 s
timeout. (The model name recorded in the log is `gpt-5.6-luna`, which is also
`config.LLM_MODEL`; whether `.env` sets `OPENAI_MODEL` to the same thing is **not confirmed**,
because `.env` was not opened.)

The three decisions, from the `llm_decision` block of each file in `plans/llm/`:

| Pair | outgoing cue | incoming cue | length | bass swap bar | vocal handover bar |
|---|---|---|---|---|---|
| t01→t02 | downbeat 66 (149.02 s) | downbeat 16 (30.14 s) | 16 | **0** | 0 |
| t02→t04 | downbeat 32 (60.14 s) | downbeat 86 (139.38 s) | 16 | **11** | 0 |
| t04→t01 | downbeat 96 (158.44 s) | downbeat 54 (126.52 s) | 16 | **0** | 0 |

**The headline result.** On t01→t02 the baseline put the incoming cue at downbeat 0 (0.12 s)
and swapped the bass at bar 8, but t02's bassline does not start until 30.14 s — so 8 of the
8 bars after the swap had no bass at all: a measured 15.0 s hole at −61.5 dBFS against
−9.1 dBFS once the bass arrives (STAGE 12 and STAGE 14, measured on the bass stem). The LLM
moved the incoming cue to **downbeat 16, which is exactly where t02's bass span starts
(30.14 s in `outputs/features/t02.json`)** and swapped the bass at bar 0, so the low end
never drops out. Its own rationale, in `plans/llm/t01_to_t02.json`:

> "Start from outgoing bar 66, where it is instrumental, energetic, and its bass is active.
> Enter incoming bar 16 at its phrase boundary, where bass begins immediately; swapping bass
> at bar 0 avoids any low-end gap, and neither track has vocals during the transition."

Also on disk: `outputs/mixes/*_llm.wav` (3 files) and `outputs/qa/alignment_llm.csv` (3 rows,
all at −1.0 dBFS output).

## M3.8 Limitations

1. **The retry and fallback paths have never run against the real API.** All three pairs
   were valid on the first attempt. Those paths are covered by mocked tests only, and
   `PROJECT_LOG.txt` says so explicitly: "I should not claim they are proven in production."
2. **Plans vary between runs.** No temperature control. STAGE 14 records three runs of
   t01→t02 choosing incoming cue 16 twice and outgoing cue 16, 32 and 66 on different runs —
   all valid, all avoiding the bass hole. The saved files are the record.
3. **The model is given key information it should probably not trust** — the prompt includes
   `key` and `camelot` with a `key_note` saying they are unverified (`llm_planner.py:113`),
   and t02's key is known to be wrong.
4. **Candidate lists are truncated at 40** (`MAX_CANDIDATES_SHOWN`, `llm_planner.py:23`) with
   a trailing `...`, so the model cannot see every legal cue on a long track.
5. **Cost is an estimate from hand-typed prices**, not a bill.
6. **Two real bugs were only found by running it** (STAGE 14), which is worth saying out
   loud because it is evidence that mocked tests are not enough:
   - the invented cue index that crossed t01's region gap (fixed by `available_audio_errors`);
   - **`gain_at` was wrong at bar 0.** An envelope with a step *on* its first bar — exactly
     what "bass swap at bar 0" produces — returned the value *before* the step, because the
     "hold the first value" shortcut ran before the "later value wins" rule. The baseline
     could never produce that shape, so the bug could not appear until the LLM chose bar 0.
     The fix is the `bar == first_bar` branch at `plan.py:90-99`.
7. **Nothing validates the LLM plans on disk in the test suite.** `tests/test_validate.py:270`
   and the two "real plan" tests in `tests/test_baseline.py` only read `plans/baseline/`.

---

# M4 — The validator and the rule-based baseline

## M4.1 Purpose

Two things that belong together. The **baseline planner** is the control condition: a
deliberately simple, always-the-same rule-based planner, so that when a mix sounds wrong it
is easy to say why, and so the LLM has something to be compared against. The **validator**
is the referee: it reads a plan — from either planner — and checks it against the rules in
`rules.yaml`, returning a list of plain-language errors rather than raising, because at M3
those errors are handed back to the model so it can correct itself.

This milestone also owns the two shared foundations: the **plan file format** (`plan.py`)
and the **tempo measurement** (`tempo.py`) that produces the stretch ratio.

## M4.2 Data flow

```
data/tracks.csv ─────────┐
data/cache/features/*.json (downbeats) ──┐
data/tracks_wav/*.wav (for LUFS) ────────┤
data/cache/stems/*/meta.json (span check)┤
                                         ▼
               planners/baseline.make_baseline_plan()
                                         │
                                         ▼
                     plans/baseline/<out>_to_<in>.json
                                         │
                   ┌─────────────────────┴─────────────────────┐
                   ▼                                           ▼
      scripts/make_plan.py:validate()               src/djmix/validate.py:validate()
      (shape + stem-span checks, step 2)            (the musical rules, from rules.yaml)
```

| | |
|---|---|
| In | `data/tracks.csv`, the cached downbeats, the converted WAVs, the stem `meta.json` files, `rules.yaml` |
| Out | `plans/baseline/t01_to_t02.json`, `t02_to_t04.json`, `t04_to_t01.json` |
| Validator out | a Python list of error strings (empty = valid). Nothing is written to disk. |

### The plan file format

Defined in the docstring of `src/djmix/plan.py:7`, `schema_version: "1"`. The important
rules:

- **Every time is in ORIGINAL, un-stretched track seconds** (`plan.py:38`). The renderer
  applies the stretch itself. This is what lets a plan be checked by hand against the
  track's own downbeat list.
- **Gain envelopes count bars from the start of the transition.** Bar 0 is the first
  transition downbeat; bar 16 is the end of a 16-bar transition; negative bars reach back
  into the lead-in.
- **Two breakpoints on the same bar mean an instant step, and the later value wins.**

## M4.3 Code map

| File:line | Function | What it does |
|---|---|---|
| `src/djmix/tempo.py:18` | `fold_tempo` | Halve or double a tempo until it lands in the band; raise if no power of two works. |
| `src/djmix/tempo.py:62` | `refine_tempo_from_downbeats` | The precise tempo: least-squares line through a run of downbeats, slope = bar length. |
| `src/djmix/tempo.py:112` | `tempo_gap_pct` | `100 × |in − out| / out`. |
| `src/djmix/tempo.py:121` | `stretch_ratio` | `out_bpm / in_bpm`. |
| `src/djmix/tempo.py:133` | `tempo_gap_check` | Returns a dict with `ok`, `gap_pct`, `stretch_ratio` and a readable error naming both tempos and which track to change. Never raises. |
| `src/djmix/tempo.py:168` | `bar_seconds` | `60 × 4 / bpm`. |
| `src/djmix/plan.py:71` | `gain_at` | Reads a gain envelope at any (fractional) bar. |
| `src/djmix/plan.py:121` | `step_bars` | The bars where the envelope steps instantly — what the renderer must ramp. |
| `src/djmix/plan.py:137` | `required_span` | The original seconds each track must supply. |
| `src/djmix/plan.py:166` | `check_spans_against_stems` | Every required span must be inside the separated audio. |
| `src/djmix/plan.py:239` | `check_span_in_one_region` | …and inside **one** region, not straddling two. |
| `src/djmix/plan.py:262` | `check_plan_shape` | Fields present, lengths allowed, gains in 0…1, breakpoints in order. Shape only. |
| `src/djmix/plan.py:338` | `save_plan` | Writes JSON, then collapses each `[bar, gain]` pair back onto one line so the file is readable. |
| `src/djmix/planners/baseline.py:54` | `find_stable_downbeat` | The stable-downbeat rule (below). |
| `src/djmix/planners/baseline.py:92` | `integrated_lufs` | Integrated LUFS of one span, via `pyloudnorm`. |
| `src/djmix/planners/baseline.py:111` | `level_gains_from_lufs` | Turns two LUFS readings into two gains in 0…1. |
| `src/djmix/planners/baseline.py:131` | `baseline_envelopes` | The eight fixed envelopes: crossfade drums and other, bass swap at the midpoint, vocals out by the midpoint. |
| `src/djmix/planners/baseline.py:161` | `make_baseline_plan` | The whole planner, in six numbered steps. |
| `src/djmix/validate.py:26` | `validate` | Runs shape first, then the seven rule checks. |
| `src/djmix/validate.py:50` | `_check_length` | Transition length must be 8, 16 or 32 bars. |
| `src/djmix/validate.py:62` | `_check_gain_range` | Every gain and every `level_gain` inside 0…1. |
| `src/djmix/validate.py:81` | `_sample_bars` | The bar positions the stem rules are checked at: `length × 32` points, endpoint excluded. |
| `src/djmix/validate.py:89` | `_check_bass` | Never more than one bass at full gain. |
| `src/djmix/validate.py:109` | `_check_vocals` | Vocals never audible from both tracks at once. |
| `src/djmix/validate.py:158` | `_check_tempo` | Gap within the limit, both tempos in the band (+ tolerance), ratio matches the tempos. |
| `src/djmix/validate.py:208` | `_check_cues_on_downbeats` | Both cues on a real downbeat, within `downbeat_tolerance_ms`. |
| `src/djmix/validate.py:240` | `_check_key` | Key clash — **switched off** in v0. |
| `scripts/make_plan.py:38` | `validate` (local) | The step-2 checks: shape + both stem-span checks. Note this is a *different* function from `djmix.validate.validate` (Discrepancy **D3**). |
| `scripts/make_plan.py:53` | `print_cue_check` | `--check`: prints each cue next to its nearest downbeat and the stem regions. |

## M4.4 How it works, step by step

### The baseline planner — `make_baseline_plan` (`baseline.py:161`)

**Step 1 — beats and a coarse tempo** (`baseline.py:184-200`). For each side, load the
cached beats and downbeats, take a coarse tempo from `tempo_bpm(beats, 1, 8)`, and fold it
into the 120–128 band with `fold_tempo`. The coarse tempo is used **only** to fold and to
catch a hopeless pair early; it is explicitly not precise enough to build a stretch ratio
from.

**Step 2 — cue points, before the precise tempo** (`baseline.py:202-218`). This ordering is
deliberate: the tempo is fitted over exactly the window the cue guarantees to be regular.

**The stable-downbeat rule** — `find_stable_downbeat` (`baseline.py:54`):

```
gaps       = diff(downbeats)                       # the length of every bar
median_bar = median(gaps)
a downbeat at index i is usable when, for every gap in
    gaps[i − bars_before : i + bars_after],
    |gap − median_bar| <= STABLE_BAR_TOLERANCE * median_bar        # 10%
```

`prefer="last"` scans from the end (used for the outgoing track, so the mix leaves as late
as possible); `prefer="first"` scans from the start (used for the incoming track). If no
index qualifies, it **raises** rather than guessing.

Why this exists, measured on the real tracks (verified from the cached downbeat lists):

- **t01** starts at 20.90 s and then has a **6.62 s gap** between downbeats 1 and 2, where
  the median bar is 1.88 s — a +252% outlier. Without the rule the incoming cue for
  t04→t01 would be downbeat 0 at 20.90 s and the transition would run straight through that
  hole. With it, the cue moves to **downbeat 3 at 30.88 s**, which is what
  `plans/baseline/t04_to_t01.json` contains.
- **t02**'s final bar is truncated to **0.94 s** (−50%). Without the rule the outgoing cue
  for t02→t04 would include that half bar; with it the cue steps back from #183 to
  **#182 (341.40 s)**, which is what the plan contains.
- **t04** has 26 irregular gaps out of 115, concentrated at indices 0–23. The incoming cue
  for t02→t04 is pushed to **#24 (28.90 s)**, again matching the plan.

**Step 3 — the precise tempo** (`baseline.py:220-238`). `refine_tempo_from_downbeats`
(`tempo.py:62`) fits a straight line through the downbeats of exactly that window:

```
steps            = 0, 1, 2, … n
slope, intercept = polyfit(steps, downbeat_times, 1)
bar_seconds      = slope
bpm              = 60 * 4 / slope
residual_std_ms  = std(downbeat_times − (slope*steps + intercept)) * 1000
```

The window is 24 bars (25 downbeats) on each side: `lead_in + length` for the outgoing
track, `length + lead_out` for the incoming one. The fitted bpm is then multiplied by the
same fold factor the coarse tempo used, so the two agree.

**Step 4 — the gap check** (`baseline.py:240-246`), on the *precise* tempos. Raises if
`gap_pct > MAX_TEMPO_GAP_PCT` (6%).

**Step 5 — loudness** (`baseline.py:293-301`). `integrated_lufs` measures each track over
exactly the span it plays in the excerpt — `required_span` for that role, which is why the
plan skeleton is assembled *before* this step. Then:

```
quieter    = min(out_lufs, in_lufs)
difference = this_track_lufs − quieter          # 0 for the quieter track
gain       = 10 ** (−difference / 20)           # linear
```

The **quieter track keeps gain 1.0** and the louder one is turned down to meet it. Turning
the quieter one up would need a gain above 1, which the rules forbid and which could clip;
the final −1 dBFS normalisation brings the whole mix back up anyway.

**Step 6 — a rationale in words** (`baseline.py:303-315`), for the report and for comparison
with the LLM's.

**The baseline envelopes** (`baseline_envelopes`, `baseline.py:131`), with `middle = length/2`:

| Stem | Outgoing | Incoming |
|---|---|---|
| drums | `[[0,1],[16,0]]` — fade out across the whole transition | `[[0,0],[16,1]]` |
| other | `[[0,1],[16,0]]` | `[[0,0],[16,1]]` |
| bass | `[[0,1],[8,1],[8,0],[16,0]]` — hold, then **cut instantly at the midpoint** | `[[0,0],[8,0],[8,1],[16,1]]` |
| vocals | `[[0,1],[8,0],[16,0]]` — gone by the midpoint | `[[0,0],[8,0],[16,1]]` |

### The validator — `validate` (`validate.py:26`)

Shape first (`check_plan_shape`): without the right fields the rules cannot be checked at
all, so it returns early if the shape is broken. Then seven checks, each reading its
thresholds out of `rules.yaml` via `config.RULES`.

**How the stem rules are sampled.** `_sample_bars` (`validate.py:81`):

```
np.linspace(0.0, length_bars, length_bars * 32, endpoint=False)
```

32 points per bar, with the endpoint **excluded**. A step lasts one sample, so checking only
at the breakpoints would miss what happens between them; and bar 16 of a 16-bar transition
is the first bar *after* it, where the outgoing track is already silent — sampling it was a
real bug, fixed in STAGE 12.

**The bass rule** (`_check_bass`, `validate.py:89`): at every sampled bar, count how many of
the two bass envelopes are at or above `bass_full_gain_threshold` (0.999). More than
`max_full_gain_bass` (1) is an error.

**The vocal rule** (`_check_vocals`, `validate.py:109`) is cleverer than a pure gain check.
Two things can make a vocal inaudible: the plan turning it down, *or* the track simply not
singing in that bar. So if the plan records `vocal_active_bars`, a bar where neither track
is actually singing is not counted as an overlap. If no activity data is present, gains alone
decide and the error message says so.

**The tempo rule** (`_check_tempo`, `validate.py:158`) does three things: the 6% gap, the
BPM band with its tolerance, and a consistency check that
`time_stretch_ratio ≈ outgoing_bpm / incoming_bpm` within 1e-3 — a plan can claim any ratio,
and this is what stops it.

**The cue rule** (`_check_cues_on_downbeats`, `validate.py:208`): find the nearest downbeat
to each cue and require the difference to be under `downbeat_tolerance_ms` (1.0 ms). If no
downbeat data is supplied, it returns the string
`"NOTE: cue points were not checked … This rule was skipped, not passed."` — a rule that
cannot be checked is **never** silently passed.

## M4.5 Design decisions and why

| Decision | Where | Why, and the evidence |
|---|---|---|
| **`rules.yaml` is the single source of truth** | `rules.yaml:1-5`, `config.load_rules` (`config.py:45`) | After the STAGE 7 audit found the rules written in three places (CLAUDE.md, config.py, rules.yaml) with the 6% gap and the 120–128 band in *no* code at all, STAGE 12 moved them into one file that `config.py` reads at import. A test proves it is real: editing `allowed_lengths_bars` to exclude 16 makes a previously valid 16-bar plan fail (`tests/test_validate.py:194`). |
| **The validator returns errors, never raises** | `validate.py:3-6` | At M3 the error list is sent straight back to the model. Error text is written to be read by a person *and* by a model: "Transition length 12 bars is not allowed; use 8, 16 or 32" is useful; "invalid length" is not. |
| **A rule that cannot be checked is reported as skipped** | `validate.py:213-214` | Silently passing an unchecked rule would be the worst possible outcome. |
| **Cue points chosen BEFORE the tempo is fitted** | `baseline.py:202-232` | The fit is only valid over a run of regular bars, and `find_stable_downbeat` is what guarantees that run. STAGE 11 changed the planner's order for exactly this reason. |
| **Local least-squares tempo fit, not the 8-beat median** | `refine_tempo_from_downbeats`, `tempo.py:62` | The single most important measurement in the project. STAGE 11 measured the cost of the coarse tempo: ratios were 0.54% and 0.50% wrong on two pairs, which is **179 ms and 141 ms of drift** over 16 bars — about a third of a beat. After the fit: −7.6 / +17.5 / +15.1 ms. |
| **It must be a LOCAL fit** | `tempo.py:76-79` | Fitted over whole tracks the residual std is 549 ms (t01), 67 ms (t02) and **2536 ms** (t04), because one missing downbeat shifts every later index and bends the line. Fitted over the checked window: 5.4–8.8 ms, which is exactly the ±10 ms the 20 ms grid predicts. |
| **LUFS, not RMS** | `integrated_lufs`, `baseline.py:92` | STAGE 10 measured both over the same spans. On t02→t04 they **disagree about which track is louder**: RMS says t02 is 1.69 dB louder and would pull it down to 0.82; LUFS says they are level (0.13 LU apart) and leaves them alone. RMS counts raw energy, so a bass-heavy track reads loud without sounding loud. |
| **The quieter track keeps gain 1.0** | `level_gains_from_lufs`, `baseline.py:111` | Keeps every gain inside 0…1, which the rules require, and avoids clipping. The final normalisation restores the level — measured: the t04→t01 baseline needed +7.42 dB of make-up gain (`outputs/qa/alignment.csv`). |
| **The bass swap is an instant step, not a crossfade** | `baseline.py:143-144`, `rules.yaml:31` | Two basslines at part gain at the same time is exactly what `max_full_gain_bass: 1` forbids; the low end fights itself and sounds muddy. |
| **`bpm_band_tolerance: 0.5`** | `rules.yaml:69`, STAGE 13 | The fitted tempos are t02 = 128.0268 and t01 = 128.0167 — a few hundredths **above** a ceiling written by hand as a round number. Two of three plans were rejected on a rounding boundary. The decision was to add a **separately named** tolerance with the reasoning written beside it, not to edit the band: the nominal 120–128 is unchanged and is still what the project claims, and the error message still quotes it. 0.5 BPM is 0.4% at 128 BPM, more than ten times smaller than the 6% gap limit that actually decides whether two tracks can be mixed. |
| **Key clash defined but `enforce_key_clash: false`** | `rules.yaml:77`, `validate._check_key` | Rejecting a plan on a number the project has measured to be wrong 1 time in 3 would reject good mixes and accept bad ones (M2.7 table). |
| **Two separate span checks** | `plan.py:166` and `plan.py:239` | `check_spans_against_stems` takes the *widest* span per track, so a plan asking for audio in the gap between t01's head and tail would slip through. `check_span_in_one_region` catches that, because the renderer reads one region at a time. |
| **`save_plan` collapses `[bar, gain]` onto one line** | `plan.py:338`, `_collapse_number_pairs` (`plan.py:354`) | Plain `json.dumps(indent=2)` puts every number on its own line, turning one envelope into 20+ lines. These files are meant to be checked by hand. Still valid JSON. |
| **Plans store paths relative to the project root** | `baseline.py:194` | A plan reads clearly and still works if the project folder moves. |

## M4.6 Tests

| File | Tests | What the most important ones prove |
|---|---|---|
| `tests/test_validate.py` | 27 | The file is mostly **bad plans**, by design (docstring: "A validator that always passes is worse than no validator"). The five headline rejections are at lines 60, 69, 78, 88 and 98. `test_the_validator_reads_its_thresholds_from_rules_yaml` (line 194) proves the single source of truth. `test_without_downbeats_the_cue_rule_is_reported_as_skipped_not_passed` (line 186) proves the skipped-not-passed rule. `test_vocals_may_overlap_when_neither_track_is_actually_singing` (line 165) and its partner at line 175 prove the activity-aware vocal rule works in both directions. The six tolerance tests (lines 219–267) pin the STAGE 13 decision, including `test_the_tolerance_does_not_open_the_band_wide` (128.6, 119.4, 130, 115 all still rejected) and `test_the_band_error_still_names_the_nominal_band`. |
| `tests/test_baseline.py` | 31 | `find_stable_downbeat` is tested with grids **copied from the real tracks**: `test_a_hole_near_the_start_pushes_the_first_cue_later` (line 40) is t01's 6.62 s hole; `test_a_truncated_final_bar_pushes_the_last_cue_earlier` (line 55) is t02's 0.94 s bar. `test_a_wobble_with_no_clear_run_after_it_raises_rather_than_guessing` (line 77) proves it refuses. `test_the_fit_sees_through_grid_quantisation` (line 233) snaps a perfect grid to 20 ms and requires the fitted bar length back to within 0.5 ms — this is the whole justification for the fit. `test_every_real_plan_ratio_matches_its_fitted_bar_periods` (line 264) checks the three plans on disk. `test_no_two_basses_and_no_two_vocals_for_every_allowed_length` (line 172) is the envelope invariant. |
| `tests/test_plan.py` | 36 | `gain_at` is pinned at lines 47–112, including `test_two_breakpoints_on_the_same_bar_make_an_instant_step` (line 81) and `test_a_step_does_not_fade_on_the_way_in` (line 89). `test_drums_crossfade_adds_up_across_the_transition` (line 145) checks the two drum gains sum to 1 everywhere. `required_span` is pinned at lines 156–183, including `test_incoming_span_uses_its_own_bar_length_not_the_outgoing_one` (line 172). `test_a_span_straddling_two_regions_is_rejected` (line 237) is the t01-gap guard. |
| `tests/test_tempo.py` | 20 | `fold_tempo` is tested on synthetic tempos (63→126, 252→126, 31.5→126, 100→error) because **the real tracks cannot exercise it** — all three are already in band. `test_the_three_v0_pairs_all_pass_the_gap_check` (line 98) and `test_gap_exactly_on_the_limit_is_allowed` (line 123) pin the boundary. |

**114 of the 257 tests belong to this milestone.**

## M4.7 Evidence on disk

`plans/baseline/` — three plans, every one valid against the live rules file:

| Pair | out cue (downbeat #) | out BPM | in cue (#) | in BPM | gap % | stretch | out gain | in gain |
|---|---|---|---|---|---|---|---|---|
| t01→t02 | 212.780 s (#100) | 127.9612 | 0.120 s (#0) | 127.9286 | 0.025 | 1.000254 | 1.0000 | 0.3454 |
| t02→t04 | 341.400 s (#182) | 128.0242 | 28.900 s (#24) | 125.9975 | 1.583 | 1.016085 | 1.0000 | 0.9851 |
| t04→t01 | 164.160 s (#99) | 126.0077 | 30.880 s (#3) | 128.0032 | 1.584 | 0.984411 | 0.2045 | 1.0000 |

Every cue was verified against the cached downbeat lists for this walkthrough: `t01[100] =
212.78`, `t02[0] = 0.12`, `t02[182] = 341.40`, `t04[24] = 28.90`, `t04[99] = 164.16`,
`t01[3] = 30.88` — all exact, because the planner picks cues **from** the downbeat list
rather than computing a time and rounding to it.

Each plan also carries its own working, in `tempo_fit` (`_fit_record`, `baseline.py:35`):
the window used, the number of downbeats (25 in every case), the residual std and max, the
old coarse tempo, and the difference between them. For t01→t02's outgoing side:
`window 197.78–242.80 s, 25 downbeats, residual_std 8.19 ms, residual_max 17.17 ms,
coarse 127.6596, difference +0.3016`.

`rules.yaml` itself is the evidence that the rules are live: `version: 1, status: live`
(asserted by `tests/test_validate.py:210`).

## M4.8 Limitations

1. **The baseline uses tempo and loudness only.** `key` is `null` in every plan it writes
   (`baseline.py:262`).
2. **The bass hole is a genuine fault in the baseline and was deliberately left in**
   (STAGE 12): 52.5 dB, 15.0 s, on t01→t02. Fixing it needs content-aware cue choice, which
   is the LLM's job.
3. **LUFS is measured on the full mix, not on the stems**, while the renderer plays stems
   through gain envelopes (`baseline.py:99-101`). It removes a 13.8 LU difference, which is
   the problem being solved, but it is not exact.
4. **`fold_tempo` cannot be exercised by the real tracks** — all three are already in band,
   so its tests are synthetic.
5. **The vocal rule falls back to gains alone** when no `vocal_active_bars` are present —
   and **no planner on disk writes that field**, so in practice the rule is always judged on
   gains (Discrepancy **D4**).
6. **`downbeat_tolerance_ms: 1.0`** is far tighter than the 20 ms grid the downbeats come
   from. It works because both planners take cues straight from the list, but it would reject
   any hand-written cue time.
7. **The `--check` output and the validator are two different code paths.**
   `scripts/make_plan.py:38` defines its own local `validate()` that does **not** call
   `djmix.validate.validate`, so running `make_plan.py` does not apply the musical rules
   (Discrepancy **D3**).

---

# End-to-end example: `t01_to_t02`

One pair, traced from `data/tracks.csv` to three WAVs. Every number below was read from the
files named.

## Step 0 — the inputs

`data/tracks.csv`:

```
t01,Song1.mp3,Calvin Harris,Feel So Close (Extended Mix),128,,yes,vocals; 4/4
t02,Song2.mp3,deadmau5,Fifths (Original Mix),128,,no,instrumental
```

`scripts/convert_to_wav.py` produced `data/tracks_wav/Song1.wav` (246.364 s) and
`Song2.wav` (378.937 s), both 44 100 Hz stereo.

## Step 1 — beats

`get_beats` wrote `data/cache/features/t01/beats_beat_this_final0_v2_4dea9413c24c.json`
(117 downbeats, 461 beats) and `.../t02/beats_beat_this_final0_v2_e610250334cf.json`
(200 downbeats, 793 beats). Coarse tempo for both: **127.660 BPM**
(`outputs/features/*.json`, field `bpm_coarse`).

t01's first downbeat gaps are `1.94, 6.62, 1.42, 1.88, 1.86, 1.88, 1.88` — the 6.62 s hole
is the second one. t02's last gap is `0.94` s.

## Step 2 — stems

Both tracks are outgoing and incoming, and neither is short enough for its regions to
overlap, so four folders exist:
`t01/..._head_0.0-120.0`, `t01/..._tail_126.4-246.4`, `t02/..._head_0.0-120.0`,
`t02/..._tail_258.9-378.9` — each with `drums.wav`, `bass.wav`, `other.wav`, `vocals.wav`
and `meta.json`.

## Step 3 — the baseline plan

`plans/baseline/t01_to_t02.json`:

| Field | Value | What it means |
|---|---|---|
| `outgoing.cue_s` | **212.780 s** | t01 downbeat **#100** — the latest downbeat with 8 regular bars before it and 16 after. Verified: `t01_downbeats[100] == 212.78`. |
| `outgoing.bpm` | **127.9612** | Fitted over 25 downbeats from 197.78 s to 242.80 s, residual std 8.19 ms. The coarse tempo was 127.6596, so the fit moved it by +0.3016 BPM. |
| `outgoing.bar_seconds` | 1.875569 | `60×4/127.9612`. |
| `outgoing.lufs` / `level_gain` | **−17.61 LUFS / 1.0000** | t01 is the quieter track, so it keeps full gain. |
| `incoming.cue_s` | **0.120 s** | t02 downbeat **#0** — the first downbeat with 24 regular bars after it. |
| `incoming.bpm` | **127.9286** | Fitted over 25 downbeats from 0.12 s to 45.14 s, residual std 6.49 ms. |
| `incoming.lufs` / `level_gain` | **−8.37 LUFS / 0.3454** | t02 is 9.24 LU louder, so it is turned down. Check: `10^(−9.24/20) = 0.3451` ✓. |
| `incoming.time_stretch_ratio` | **1.000254** | `127.9612 / 127.9286`. t02 plays 0.025% faster. |
| `transition` | 16 bars, lead-in 8, lead-out 8, `bar_seconds` 1.875569, `length_seconds` 30.009 | 32 bars total ≈ 60.0 s. |
| `gains.outgoing.bass` | `[[0,1.0],[8.0,1.0],[8.0,0.0],[16,0.0]]` | **Bass swap at bar 8** — the midpoint. Instant, because two breakpoints share bar 8. |
| `gains.incoming.bass` | `[[0,0.0],[8.0,0.0],[8.0,1.0],[16,1.0]]` | t02's bass takes over at the same instant. |
| `gains.outgoing.vocals` | `[[0,1.0],[8.0,0.0],[16,0.0]]` | t01's vocal fades out over the first 8 bars. |
| `gains.incoming.vocals` | `[[0,0.0],[8.0,0.0],[16,1.0]]` | t02's vocal stem stays silent until bar 8. |
| `gains.*.drums` and `.other` | `[[0,1.0],[16,0.0]]` / `[[0,0.0],[16,1.0]]` | Straight crossfade across all 16 bars. |

The spans this plan needs, from `required_span`: t01 **197.775–242.789 s** (inside its
`tail` region, 126.364–246.364) and t02 **0.120–45.145 s** (inside its `head` region,
0–120). Both fit in one region each. ✓

**The flaw.** `outputs/features/t02.json` says t02's bass span is `[[30.14, 118.26]]`. The
bass swap happens 8 bars after the cue at 0.12 s — that is 0.12 + 8 × 1.876 = **15.1 s**,
but t02's bass does not start until **30.14 s**. So for the whole second half of the
transition there is no bass at all: the measured hole, 15.0 s at −61.5 dBFS against
−9.1 dBFS once it arrives.

## Step 4 — the LLM plan

`plans/llm/t01_to_t02.json`. The model saw both feature summaries, the rules, and the
candidate index lists, and returned:

```json
{"outgoing_cue_downbeat": 66, "incoming_cue_downbeat": 16, "length_bars": 16,
 "bass_swap_bar": 0, "vocal_handover_bar": 0}
```

| Field | Value | What it means |
|---|---|---|
| `outgoing.cue_s` | **149.020 s** | t01 downbeat **#66**. The model's words: "where it is instrumental, energetic, and its bass is active". |
| `outgoing.bpm` | **127.9675** | Fitted 134.02–179.02 s, residual std 5.87 ms (a tighter window than the baseline's 8.19). |
| `incoming.cue_s` | **30.140 s** | t02 downbeat **#16** — exactly where its bass span starts. |
| `incoming.bpm` | **128.0252** | Fitted 30.14–75.14 s, residual std 5.86 ms. |
| `incoming.time_stretch_ratio` | **0.999549** | `127.9675 / 128.0252`. t02 plays 0.045% *slower* here — the opposite direction from the baseline, because a different window measured a slightly different tempo. |
| `outgoing.lufs` / gain | −17.72 / **1.0000** | |
| `incoming.lufs` / gain | −7.09 / **0.2943** | 10.63 LU louder → `10^(−10.63/20) = 0.2941` ✓. |
| `gains.outgoing.bass` | `[[0,1.0],[0.0,1.0],[0.0,0.0],[16,0.0]]` | **Bass swap at bar 0.** The step sits on the envelope's first bar — the case that exposed the `gain_at` bug. |
| `gains.incoming.bass` | `[[0,0.0],[0.0,0.0],[0.0,1.0],[16,1.0]]` | t02's bass is at full gain from the very first sample of the transition. |
| `gains.*.vocals` | handover at bar 0 | t01's vocal is cut at bar 0; t02's fades in across all 16 bars (and t02 is instrumental there anyway). |

Verified by evaluating `gain_at` on the file: at bar 0 the outgoing bass is **0.000** and the
incoming bass is **1.000**; at bar 15.9 they are still 0.000 / 1.000. The hole is gone.

Spans: t01 **134.016–179.028 s** (inside the tail region) and t02 **30.140–75.131 s**
(inside the head region). ✓

## Step 5 — the three renders

| File | Made by | Cues used | Duration | Peak before | Normalise gain | Output |
|---|---|---|---|---|---|---|
| `outputs/mixes/t01_to_t02_naive.wav` | `scripts/render_naive.py` from the **baseline** plan | 212.78 / 0.12 | 60.018 s | 1.1026 | 0.808301 (−1.85 dB) | −1.0 dBFS |
| `outputs/mixes/t01_to_t02_baseline.wav` | `scripts/render_plan.py --all` | 212.78 / 0.12 | 60.018 s | 0.5433 | 1.640570 (**+4.30 dB**) | −1.0 dBFS |
| `outputs/mixes/t01_to_t02_llm.wav` | `scripts/render_plan.py --dir plans/llm` | 149.02 / 30.14 | 60.015 s | 0.6377 | 1.397596 (+2.91 dB) | −1.0 dBFS |

The baseline needing **+4.30 dB** of make-up gain is the LUFS matching doing its job: it
pulled t02 down to meet t01, so the whole mix came out quiet and the final normalisation put
it back. The naive mix needed turning *down*, because nothing held it back.

Alignment (`outputs/qa/alignment.csv` and `alignment_llm.csv`):

| Mix | predicted drift | measured drift | constant offset | confidence | verdict |
|---|---|---|---|---|---|
| baseline | −7.62 ms | −5.0 ms | **+21.0 ms** | 0.824 / 0.545 | WARN |
| llm | +13.54 ms | +5.0 ms | +7.0 ms | 0.809 / 0.739 | WARN |

Both are WARN, and in both cases it is the **constant offset**, not drift — the 20 ms beat
grid, not the stretch ratio. The LLM render has a smaller offset (+7.0 vs +21.0 ms) but its
two methods disagree by 8.54 ms, just inside the 10 ms limit.

**Not confirmed:** whether any of these three files actually sounds good. Nothing in the
project has been listened to.

## The comparison this pair is for

Three versions of the same 60 seconds, same tracks, same final loudness:

- **naive** — full mixes, equal-gain crossfade, no loudness matching. STAGE 12 measured its
  LUFS per 10-second segment: −18.6, −19.9, −18.6, −14.3, −10.1, −8.5 — it climbs **10.1 LU**
  from start to end, because t02 simply arrives louder.
- **baseline** — stems, scripted envelopes, LUFS matched: −12.6, −13.8, −15.5, −16.1, −13.2,
  −11.6 — it ends within **1.0 LU** of where it started. The dip in segments 3–4 is the bass
  hole showing up independently.
- **llm** — the same machinery, but with cues chosen from the per-bar features, and no bass
  hole at all.

---

# Configuration reference

## `src/djmix/config.py`

Everything in one table. "Used by" lists the places that actually read it (verified by
searching the whole tree, excluding `.venv`).

### Paths

| Name | Line | Value | Used by |
|---|---|---|---|
| `ROOT` | 5 | the project folder (2 levels up from `config.py`) | everywhere (27 references) |
| `TRACKS_DIR` | 6 | `data/tracks` | `scripts/convert_to_wav.py:39` only |
| `TRACKS_WAV_DIR` | 7 | `data/tracks_wav` | `separate_all.py`, `make_plan.py`, `make_features.py`, `plan_llm.py` |
| `TRACKS_CSV` | 8 | `data/tracks.csv` | the four scripts that read the track list |
| `CACHE_DIR` | 9 | `data/cache` | only inside `config.py` |
| `FEATURES_DIR` | 10 | `data/cache/features` | `analyze/beats.py:97` (the **beat** cache — not the summaries, see **D2**) |
| `STEMS_DIR` | 11 | `data/cache/stems` | `separate.cache_dir`, `render.find_stem_region`, `plan.stem_region_spans`, tests |
| `CHECKS_DIR` | 12 | `outputs/checks` | `clicks.py`, `spike_beats.py`, `beat_qa.py` |
| `QA_DIR` | 13 | `outputs/qa` | `beat_qa.py`, `msaf_qa.py`, `render_plan.py`, `plan_llm.py` |
| `MIXES_DIR` | 14 | `outputs/mixes` | `render_plan.py`, `render_naive.py` |

### Audio format

| Name | Line | Value | What it controls |
|---|---|---|---|
| `SAMPLE_RATE` | 17 | `44100` | The project's one sample rate. Used by `render.render_plan`, `render_naive`, tests. Demucs checks the audio matches the model's rate (`separate.py:232`). |
| `CHANNELS` | 18 | `2` | Stereo. The output buffer's width (`render.py:154`). |

### Beat tracking

| Name | Line | Value | What it controls |
|---|---|---|---|
| `BEAT_BACKEND` | 22 | `"beat_this"` | Which backend `get_beats` uses by default. `"librosa"` is the fallback. |
| `BEAT_THIS_CHECKPOINT` | 24 | `"final0"` | Which Beat This model (~78 MB). `"small0"` (~8 MB) is the faster option mentioned in the README. |

### Separation

| Name | Line | Value | What it controls |
|---|---|---|---|
| `DEMUCS_MODEL` | 28 | `"htdemucs"` | The separation model. Its stem order is checked at run time against `STEM_NAMES` (`separate.py:237`). |
| `REGION_SECONDS` | 32 | `120.0` | How much of a track is separated per role. Used by `separate.region_bounds`. |
| `V0_PAIRS` | 36 | `[("t01","t02"),("t02","t04"),("t04","t01")]` | The three pairs. Read by `separate.roles_from_pairs`, `make_plan.py`, `plan_llm.py`, `make_features.py`, `check_keys.py`. t03 is excluded. |

### Transition planning (the values that come from `rules.yaml`)

| Name | Line | Value | Source | What it controls |
|---|---|---|---|---|
| `RULES_FILE` | 42 | `rules.yaml` | — | Read at import by `load_rules` (line 45). |
| `RULES` | 56 | the whole `rules:` block | `rules.yaml` | Passed to `validate.validate` and `llm_planner.build_prompt`. |
| `BPM_MIN` / `BPM_MAX` | 58–59 | `120.0` / `128.0` | `rules.yaml:51-52` | The nominal band. `fold_tempo` folds into it. |
| `BPM_BAND_TOLERANCE` | 62 | `0.5` | `rules.yaml:69` | The measurement tolerance on the band. |
| `BPM_MIN_ACCEPTED` / `BPM_MAX_ACCEPTED` | 63–64 | `119.5` / `128.5` | derived | **Used by no production code** — only by `tests/test_validate.py:222-223`. `validate._check_tempo` recomputes the bounds itself (**D12**). |
| `MAX_TEMPO_GAP_PCT` | 65 | `6.0` | `rules.yaml:48` | `tempo.tempo_gap_check` default. |
| `ALLOWED_LENGTHS_BARS` | 66 | `(8, 16, 32)` | `rules.yaml:25` | `plan.check_plan_shape`, both planners, `validate._check_length`. |
| `DEFAULT_LENGTH_BARS` | 67 | `16` | `rules.yaml:26` | The transition length both planners use unless told otherwise. |
| `LEAD_IN_BARS` | 68 | `8` | config only | Bars of the outgoing track before the transition. |
| `LEAD_OUT_BARS` | 69 | `8` | config only | Bars of the incoming track after it. 8+16+8 = 32 bars ≈ 60 s at 128 BPM. |
| `STABLE_BAR_TOLERANCE` | 75 | `0.10` | config only | A bar counts as regular if it is within 10% of the median. Used by `baseline.find_stable_downbeat` and `llm_planner.candidate_cue_indices`. |

### Rendering

| Name | Line | Value | What it controls |
|---|---|---|---|
| `RAMP_MS` | 82 | `5.0` | The linear ramp applied at every instant gain step, so the bass swap does not click. ~1% of a beat at 128 BPM. |
| `TIME_STRETCH_HIGH_QUALITY` | 90 | `False` | Picks pedalboard's R2 engine over the default R3. R3 was measured to stretch 0.12% further than asked (≈36 ms over 16 bars); R2 measured 0.003%. |
| `ALIGNMENT_WARN_MS` | 95 | `10.0` | Below this two kicks fuse into one sound. |
| `ALIGNMENT_FAIL_MS` | 96 | `25.0` | Above this they are clearly two separate hits. |
| `ALIGNMENT_DISAGREE_MS` | 99 | `10.0` | If predicted and measured drift differ by more than this, neither is trusted → `CHECK BY EAR`. |
| `MIN_CORRELATION` | `render.py:256` | `0.25` | Below this the correlation window is too weak to give an honest answer. |
| `ENVELOPE_RATE` | `render.py:233` | `1000` Hz | The rate the loudness envelope is decimated to before correlating. |
| `RENDERER_VERSION` | `render.py:29` | `"1"` | Recorded in every render result. |
| `WRAPPER_VERSION` | `separate.py:32` / `beats.py:27` | `"1"` / `"2"` | Bumped to invalidate old caches. |

### Analysis

| Name | Line | Value | What it controls |
|---|---|---|---|
| `VOCAL_ACTIVE_DBFS` | 104 | `-40.0` | A bar has vocals when the vocal stem's RMS is above this. `energy.vocal_activity`. |
| `BASS_ACTIVE_DBFS` | 105 | `-40.0` | Same for bass. `energy.bass_activity`. |
| `SECTION_ENERGY_JUMP_DB` | 123 | `3.0` | A bar-to-bar energy change this big marks a section boundary. `structure.detect_boundaries`. |
| `SECTION_SNAP_BARS` | 124 | `8` | Boundary candidates snap to this grid. |
| `SILENCE_DBFS` | `energy.py:23` | `-120.0` | What a bar of digital silence reports. |
| `BARS_PER_BLOCK` | `structure.py:14` | `16` | The fixed-block size. |
| `BEATS_PER_BAR` | `beats.py:26` | `4` | 4/4 only. |
| `QA_*` | `beats.py:164-168` | 2.0 / 0.95 / 3.0 / 3.0 / 8 | `qa_beats` thresholds: tempo agreement %, minimum fraction of 4-beat bars, max % from the human guess, half/double window, and the 8-beat span used for tempo. |

### LLM

| Name | Line | Value | What it controls |
|---|---|---|---|
| `LLM_MODEL` | 109 | `"gpt-5.6-luna"` | The fallback model name; `.env`'s `OPENAI_MODEL` overrides it. |
| `LLM_REASONING_EFFORT` | 111 | `"low"` | Sent as `reasoning={"effort": …}`. Keeps a call inside the timeout. |
| `LLM_TIMEOUT_S` | 112 | `30.0` | Per-call timeout. |
| `LLM_MAX_ATTEMPTS` | 113 | `3` | Attempts before falling back to the baseline. |
| `LLM_PRICES_USD_PER_MTOK` | 116 | `{"gpt-5.6-luna": {"input": 1.25, "output": 10.0}}` | Hand-entered, used only for the cost **estimate** in the log. |

### Output

| Name | Line | Value | Source | What it controls |
|---|---|---|---|---|
| `OUTPUT_PEAK_DBFS` | 127 | `-1.0` | `rules.yaml:81` | The final normalisation target, in `render.render_plan`, `render_naive`, `clicks.write_click_overlay`. |

### `.env` (never opened for this walkthrough; names from `.env.example`)

| Name | What it does |
|---|---|
| `OPENAI_API_KEY` | The key. Loaded by `python-dotenv` and passed straight into the SDK. |
| `OPENAI_MODEL` | Overrides `config.LLM_MODEL`. Blank → the config default. |
| `LLM_ENABLED` | Kill switch. `false`/`0`/`no`/`off` → no API call at all. |

## `rules.yaml` — the single source of truth

`version: 1`, `status: live`.

| Key | Line | Value | What it controls | Read by |
|---|---|---|---|---|
| `start_on_downbeat` | 17 | `true` | Whether cues must land on a real downbeat | `validate._check_cues_on_downbeats`, `llm_planner.build_prompt` |
| `downbeat_tolerance_ms` | 21 | `1.0` | How far a cue may be from the nearest downbeat | `validate._check_cues_on_downbeats` |
| `allowed_lengths_bars` | 25 | `[8, 16, 32]` | Legal transition lengths | `config.ALLOWED_LENGTHS_BARS`, `validate._check_length`, both planners, `build_prompt` |
| `default_length_bars` | 26 | `16` | The length used when none is given | `config.DEFAULT_LENGTH_BARS` |
| `max_full_gain_bass` | 31 | `1` | How many bass stems may be at full gain at once | `validate._check_bass`, `build_prompt` |
| `bass_full_gain_threshold` | 33 | `0.999` | What counts as "full gain" for that rule | `validate._check_bass` |
| `allow_vocal_overlap` | 36 | `false` | Whether two vocals may be audible together | `validate._check_vocals`, `build_prompt` |
| `audible_gain_threshold` | 38 | `0.0` | Above this gain a stem counts as audible | `validate._check_vocals` |
| `gain_min` / `gain_max` | 42–43 | `0.0` / `1.0` | The legal gain range | `validate._check_gain_range`, `build_prompt` |
| `max_tempo_gap_pct` | 48 | `6.0` | The widest tempo gap that may be mixed | `config.MAX_TEMPO_GAP_PCT`, `validate._check_tempo`, `tempo.tempo_gap_check` |
| `bpm_min` / `bpm_max` | 51–52 | `120.0` / `128.0` | The nominal tempo band | `config.BPM_MIN/MAX`, `validate._check_tempo` |
| `bpm_band_tolerance` | 69 | `0.5` | Measurement tolerance on that band | `config.BPM_BAND_TOLERANCE`, `validate._check_tempo` |
| `max_key_clash` | 76 | `1` | The highest Camelot clash score allowed… | `validate._check_key` |
| `enforce_key_clash` | 77 | `false` | …but the rule is **off** in v0 | `validate._check_key` |
| `output_peak_dbfs` | 81 | `-1.0` | The rendered mix's peak | `config.OUTPUT_PEAK_DBFS` |

Note that four of the thresholds live **only** in `config.py`, not in `rules.yaml`:
`LEAD_IN_BARS`, `LEAD_OUT_BARS`, `STABLE_BAR_TOLERANCE` and `RAMP_MS`, plus all three
alignment thresholds and both activity thresholds. The file's own comment says "Nothing may
redefine these values anywhere else" — which is true of the values that *are* in it, but the
set of things it governs is narrower than "every threshold in the project".

---

# Discrepancies

Listed, not fixed. Each one says what was checked.

## Dead or unused code

| # | Item | Detail |
|---|---|---|
| **D1** | `render.measure_drift` (`src/djmix/render.py:328-374`) | 47 lines, never called from anywhere in `src/`, `scripts/` or `tests/` (verified by a whole-tree name search). It is the earlier bar-by-bar drift method, superseded by `measure_offset_and_drift` in STAGE 11. Its docstring is still the best explanation of *why* bar-by-bar was abandoned, which is probably why it survived. |
| **D12** | `config.BPM_MIN_ACCEPTED`, `config.BPM_MAX_ACCEPTED` (`config.py:63-64`) | Referenced only by `tests/test_validate.py:222-223`, which asserts they equal their own definitions. No production code reads them — `validate._check_tempo:176-178` recomputes `low`/`high` from `rules` directly. So the widened bounds exist in two places and a change to one would not affect the other. |
| **D20** | `config.CACHE_DIR` (`config.py:9`) | Used only inside `config.py`. `config.TRACKS_DIR` (line 6) is used by exactly one script. Harmless, but neither is the "one place to change" the file implies. |
| **D25** | Unused locals in `validate.py` | `_check_vocals` computes `length` (line 121) and discards it with `_ = length` (line 144); `_check_cues_on_downbeats` computes `tolerance_s` (line 216) and discards it with `_ = tolerance_s` (line 236) — the comparison on line 230 uses the raw milliseconds instead. Deliberate silencing of a leftover, but it is leftover. |
| **D17** | Duplicated low-frequency energy code | `analyze/beats.py:147 low_frequency_energy_at` and `scripts/beat_qa.py:76 bar_low_energy` compute the same thing. `scripts/beat_qa.py:87 longest_low_energy_run` is real breakdown-detection analysis living in a script. Both were flagged in `AUDIT.md` §5 (STAGE 7) and neither has been changed. |
| **D26** | `scripts/render_plan.py:111` | `csv.DictWriter(f, fieldnames=list(rows[0]))` raises `IndexError` if `rows` is empty. Not reachable today (the earlier `SystemExit` guards cover `--all` and `--dir`), but `--plan` with a file that fails to render would hit it. |

## Still unbuilt

| # | Item | Detail |
|---|---|---|
| **D27** | `scripts/spike_one_track.py:10` | The **only** remaining `NotImplementedError` in the project (verified by a whole-tree grep). It is deliberate and documented: not part of v0, the per-stage scripts cover everything. |

## Docs that do not match the code

| # | Item | Detail |
|---|---|---|
| **D5** | `README.md`, "Pipeline" section | Steps 2–5 are each annotated *"(not built yet — step N)"*: separation, key/structure/energy, both planners and the renderer. The **Status table immediately below says all six are built**, and the code confirms it. The Pipeline list was never updated. |
| **D7** | `README.md`, "Layout" section | Omits `src/djmix/llm.py`, `src/djmix/planners/llm_planner.py`, `scripts/plan_llm.py`, `scripts/check_keys.py` and `tests/test_llm.py`. The test list names 8 files; there are 9. |
| **D6** | `PROGRESS_SUMMARY.md` §7 | Gives `python scripts/separate_all.py --all`. `--all` is not an option — `scripts/separate_all.py:100-106` defines `--tracks`, `--force` and `--dry-run` only. The bare command does the right thing. |
| **D9** | `PROGRESS_SUMMARY.md` §1 and §6 | Says "6 rendered WAVs in `outputs/mixes/`" and "Six mixes are waiting". There are **9** (3 naive + 3 baseline + 3 llm) — the three LLM renders arrived after that sentence was written. `PROJECT_LOG.txt` correctly says nine. |
| **D10** | `AUDIT.md` | A dated read-only audit (12 November 2026, HEAD `3719f2a`) that describes the project *before* v0: "Everything downstream of beat tracking is a one-line docstring stub", "`rules.yaml` is a draft with every value commented out", "There is **no crude end-to-end run**". All three are now false. It is explicitly a snapshot, but nothing in the repo marks it superseded, and its filename does not say so. |
| **D11** | `notes/SPIKE_NOTES.md` | `CLAUDE.md` requires *"every version problem and workaround"* to be recorded here. The file stops at week 1. Two later ones are only in `PROJECT_LOG.txt`: installing **pyloudnorm with `--no-deps`** so it could not move the numpy/scipy pins (STAGE 10), and installing **openai with a constraints file** pinning numpy, scipy, librosa, numba and torch (STAGE 14). The msaf section also still reads "Decision is yours; msaf is still installed", though msaf was dropped in STAGE 8. |
| **D13** | `CLAUDE.md` | "Two owned house/EDM tracks are separated into 4 stems". `data/tracks.csv` lists **four** tracks and `config.V0_PAIRS` uses three. |
| **D18** | `README.md` Layout vs disk | `plans/handwritten/` is described as "hand-written plans for testing the renderer"; the folder contains only `.gitkeep`. |
| **D19** | `data/estimations/` | Holds `Song1.jams`, `Song2.jams`, `Song3.jams` — msaf leftovers. STAGE 5 says they "were removed from git and the script was fixed", which is true of git, but the files are still in the working tree. |
| **D2** | Two different `FEATURES_DIR` | `config.FEATURES_DIR` = `data/cache/features` (the **beat** cache, used by `analyze/beats.py:97`). `scripts/make_features.py:27`, `scripts/plan_llm.py:25` and `scripts/check_keys.py:30` each define a *local* `FEATURES_DIR` = `outputs/features` (the **summaries**). Same name, two folders. Nothing is broken, but it is a trap when reading the code aloud. |
| **D3** | Two different `validate()` | `scripts/make_plan.py:38` defines a local `validate(plan)` that runs `check_plan_shape` plus the two stem-span checks. It does **not** call `djmix.validate.validate`, so `python scripts/make_plan.py --all` never applies the musical rules (bass, vocals, tempo band, cue-on-downbeat). Those rules only run inside the LLM planner's loop and in the test suite. Two functions with the same name doing different jobs. |
| **D22** | `src/djmix/tempo.py:13` | Module docstring still says "(At step 5 those limits move again, into rules.yaml.)" — step 5 is done; they already moved. Harmless, but it reads as future work. |

## Correctness gaps in the rules themselves

| # | Item | Detail |
|---|---|---|
| **D4** | `vocal_active_bars` is never written | `validate._check_vocals:123` reads `plan[role].get("vocal_active_bars")`, and the activity-aware branch at line 131 only fires when **both** sides have it. Neither `baseline.make_baseline_plan` nor `llm_planner.expand_decision` writes that field, and no plan on disk contains it. So in production the vocal rule always falls through to the gains-only branch at line 137. The feature exists and is tested (`tests/test_validate.py:165`, `:175`) but is unreachable from the real pipeline. |

## Tests that do not prove quite what their name says

| # | Test | Detail |
|---|---|---|
| **D15** | `tests/test_validate.py:270` `test_the_three_real_plans_pass_every_rule` | It builds the downbeat grid **from the plan's own cue**: `grid[track] = [cue + i*bar for i in range(-40, 60)]` (lines 286-289). The cue is therefore a grid point by construction, so `_check_cues_on_downbeats` can never fail. The docstring says "Downbeats straight from the plan's own cue, so the cue rule is really exercised" — it is exercised in the sense that it runs, but it cannot fail. Reading the real Beat This downbeats (as `scripts/make_plan.py --check` does) would make it a genuine test. |
| **D14a** | `tests/test_render.py:122` `test_output_length_matches_the_plan` | Docstring: "8 + 16 + 8 = 32 bars". The fixture plan is `lead_in=2, length=8, lead_out=2` = **12 bars**; the assertion on line 127 correctly uses `(2 + 8 + 2)`. Only the docstring is wrong. |
| **D14b** | `tests/test_render.py:274` `test_a_wrong_tempo_shows_up_as_drift` | Docstring: "If the incoming track's bars are 1% long". The code uses `BAR * 1.002` — **0.2%**. STAGE 11 records the deliberate change (1% drifts 300 ms, outside the 120 ms search window, so it was correctly unmeasurable); the docstring was not updated. |
| **D14c** | `tests/test_render.py:133` `test_the_same_plan_renders_byte_identically_twice` | Docstring: "demucs runs with shifts=0 and time_stretch is deterministic". The test uses a **fake stem cache** (`make_stem_cache`, line 47) and never runs Demucs. What it actually proves is that the renderer and the stretcher are deterministic. Demucs' determinism was checked by hand in STAGE 9 (a forced re-run gave identical bytes), not by this test. |
| **D12b** | `tests/test_validate.py:219` `test_the_band_tolerance_is_live_in_the_rules_file` | Its last two assertions check `BPM_MIN_ACCEPTED == BPM_MIN - BPM_BAND_TOLERANCE`, i.e. that two lines of `config.py` agree with each other. Since nothing else uses those constants (**D12**), those two assertions test arithmetic, not behaviour. The first two assertions (the value is in `rules.yaml`) are real. |
| **D16** | Three tests skip silently on a fresh checkout | `tests/test_baseline.py:264`, `:286` and `tests/test_validate.py:270` all call `pytest.skip("no plans generated yet…")` when `plans/baseline/` is empty. `PROGRESS_SUMMARY.md` §2 says "257 passed, 0 skipped" and "none is a placeholder" — true on this machine because the plans exist, but on a clean clone three tests would vanish rather than fail. |
| **D28** | No test reads `plans/llm/` | The three "real plan" tests all glob `plans/baseline/*.json`. The LLM plans on disk are never validated by the suite. |

---

# Build history

From `PROJECT_LOG.txt`. Stages 1–6 are 15 October 2026; stages 7–15 are all 12 November 2026.

| Stage | What it built | Bugs found and fixed |
|---|---|---|
| **1** | Folder structure, placeholder files. | — |
| **2** | The skeleton to spec: `CLAUDE.md` rules, `.gitignore`, `tracks.csv` headers, `rules.yaml` as a stub. | — |
| **3** | The environment: Python 3.11 venv, numpy/scipy/soundfile/librosa/torch/demucs/msaf/pedalboard/pyyaml/pytest, `check_env.py`, `requirements.txt`. | librosa 1.0 needs Python 3.12 → pinned 0.11.0. msaf crashed on new scipy (`from scipy import inf`) → pinned scipy 1.11.4. **madmom could not be installed** (no C++ build tools) → `check_env.py` FAILED, nothing committed. |
| **4** | **Beat This replaces madmom.** `analyze/beats.py` with `get_beats` + JSON cache, `clicks.py`, `spike_beats.py`, `tests/test_beats.py`. | torchaudio could not load files → Beat This fell back to soundfile. M4A did not load at all. Beat This read the fake 124 BPM loop as 250 BPM (double). Committed `65bc938`. |
| **5** | Real songs (t01–t03). WAV-only rule + `convert_to_wav.py`; `qa_beats`; content-hash cache names; `beat_qa.py`, `msaf_qa.py`. | **The tempo formula was fooled by rounding** — every song read 130.43 BPM; fixed by measuring over 8 beats. A script emptied `SPIKE_NOTES.md` (restored from git). msaf wrote stray files into `data/estimations/`. **t03's downbeats fail** with every Beat This model. **msaf is no better than chance.** Committed `3c2a0aa`. |
| **6** | `PROJECT_LOG.txt` itself, plus the `CLAUDE.md` rule to update it every stage. | — |
| **7** | Read-only audit → `AUDIT.md`. | Session opened in the wrong project folder. Found: 8 files were one-line stubs that looked finished; `rules.yaml` was a draft nothing read; the rules lived in three places and the 6% gap and 120–128 band were **in no code at all**; duplicated low-frequency energy code; no git remote. |
| **8** | Housekeeping for v0: build order in `CLAUDE.md`, region-only separation decided, **msaf dropped on evidence**, t04 added, stubs made to raise `NotImplementedError`. | Corrected own claim that `msaf_qa.csv` had 8 rows (it has 6). Found that t04 had **never** been beat-QA'd. t04 came back REVIEW (76% of bars have 4 beats) — accepted as a known risk. |
| **9** | **Step 1 — separation.** `audio_io.py`, `separate.py`, `separate_all.py`, `tests/test_separate.py` (22 tests). 5 regions separated, 957 MB. | Discovered the three pairs form a **cycle**, so every track needs two regions, not one. t04's regions overlap → separate it whole. `shifts=1` would have made stems non-reproducible → `shifts=0`. **Nine stem peaks above 1.0** → stems stored as float32. **Found the 14.3 dB loudness difference between t01 and t02**, which set up step 2's LUFS matching. Corrected own claim that t04 is instrumental. |
| **10** | **Step 2 — tempo + the baseline planner.** `tempo.py`, `plan.py`, `planners/baseline.py`, `make_plan.py`, 81 new tests. pyloudnorm installed with `--no-deps`. | **t01's 6.62 s hole and t02's 0.94 s final bar** found only because `STABLE_BAR_TOLERANCE` moved the cue and the move was investigated. `json.dumps` made plans unreadable → `save_plan` collapses breakpoint pairs. Plans stored absolute Windows paths → made relative. One of the author's own tests was wrong, not the code. |
| **11** | **Step 3 — the renderer.** `render.py`, `render_plan.py`, `render_naive.py`, 25 tests. | **Finding 1: the tempo estimate was too coarse to stretch with** — 0.54% and 0.50% ratio errors = 179 ms and 141 ms of drift. Fixed by the local least-squares fit, which **reopened step 2**. **Finding 2: pedalboard's default stretcher drifts 0.12%** → `high_quality=False`. Three alignment-measurement mistakes, each fixed: correlating the finished mix (always returned 120 ms), correlating bar by bar (t01 vs itself gave −97.9 ms on bar 12), and no zero-padding (the first half was unmeasurable). Two of the author's own tests were wrong. The suite took 5.5 min → decimating the envelope to 1 kHz brought it to 3.5 min with identical numbers. |
| **12** | **Steps 4 and 5 — analysis and the validator.** `analyze/key.py`, `analyze/energy.py`, real `analyze/structure.py`, `make_features.py`; `rules.yaml` goes live; `validate.py`. `PROGRESS_SUMMARY.md` written. | **The bass hole found and measured**: 52.5 dB, 15.0 s on t01→t02 — planner deliberately left unchanged. **Two of three plans rejected** because the fitted tempos sit a few hundredths above 128 — the rule was *not* loosened; the clash was written up for a decision. `parse_camelot` crashed on an empty string. The validator sampled bar 16 of a 16-bar transition (one bar too far). Two tests asserted wording the validator does not use. |
| **13** | **The BPM band decision**: a separately named `bpm_band_tolerance: 0.5` in `rules.yaml` with the reasoning beside it. 6 new tests. | All three plans now validate. The band still bites: 128.4 accepted, 128.6 rejected, 119.4 rejected, 100 rejected. |
| **14** | **Step 6 — the LLM planner.** `llm.py`, `planners/llm_planner.py`, `plan_llm.py`, 26 mocked tests. openai installed under a constraints file. | **The bass hole is fixed** — 0 of 16 bars without bass, was 8 of 8. **Two real bugs found only by running it**: (a) the model chose a cue not in the candidate list, whose span crossed t01's region gap and crashed the renderer → the stem-region check moved into the planner; (b) **`gain_at` was wrong at bar 0**, a shape only the LLM could produce. |
| **15** | **Closing M2**: `data/key_reference.csv`, `check_keys.py`, `are_relatives`/`are_parallels`, `detect_boundaries`, 20 new tests. | **Key accuracy 2 of 3**; t02 is a parallel-major error, and one wrong key **flips the verdict on 2 of 3 pairs in both directions** — the actual evidence for `enforce_key_clash: false`. The same cause was being labelled both "bass+energy" and "energy+bass" → labels sorted, feature files regenerated. `make_features.py` was still stamping summaries with claims that had become untrue → rewritten. README corrected. |

Test count across the build: **14 → 36 → 117 → 148 → 211 → 237 → 257**.

Commits: only four exist (`65bc938`, `3c2a0aa`, `3719f2a`, `77f8a96`), all from stages 4–7.
Everything from STAGE 8 onward is **uncommitted** — a deliberate decision recorded in every
stage since ("I am not using git for now"). There is no remote.

---

# Presentation prep

## M1 — Separation and the renderer

**Say this:** "A finished track is one file where the kick, bass and vocal are already mixed
together, so Demucs splits each track back into four stems — drums, bass, other and vocals —
and I only separate the two minutes around each transition, so the cost scales with the
transition length rather than the track length. The renderer then takes a JSON plan, loads
those stems, time-stretches only the incoming track by one constant ratio so the bars line
up, applies a gain curve to each of the eight stems, sums everything in float32 and
normalises once at the end to −1 dBFS. It makes no musical decisions at all — every decision
lives in the plan, which is why the same plan always renders to byte-identical audio."

**Q1 — Why is the renderer deterministic, and how do you know?**
Two things could make it vary: Demucs' `apply_model` defaults to `shifts=1`, which applies a
*random* time shift and averages, so I pass `shifts=0` (`separate.py:259`); and
`pedalboard.time_stretch` is deterministic. I checked Demucs by hand in STAGE 9 — a forced
re-separation gave identical bytes — and `tests/test_render.py:133` renders the same plan
twice and compares SHA-1 hashes of the output files. Honest caveat: that test uses a fake
stem cache, so it proves the renderer is deterministic, not Demucs.

**Q2 — Why 32-bit float for the stems but 16-bit for the output?**
Separated stems can go outside −1…+1, and 16-bit would clip anything above 1.0 on the way to
disk. I measured the peaks: **nine** values across the five regions are above 1.0 — t02's
drums hit 1.218 and its bass 1.024. So stems are float, which costs about 957 MB. The output
is different: it has already been normalised to −1 dBFS, so there is nothing above full scale
left to preserve, and 16-bit is the normal format for something you listen to.

**Q3 — Your alignment check says "CHECK BY EAR" for two of three pairs. Isn't that a failure?**
It is a limitation, honestly reported. The check cross-correlates the two drum stems; when
the patterns are too different, the correlation drops below 0.25 and there is no trustworthy
peak — it was 0.46/−0.02 and 0.42/0.23 for those two pairs. I could have printed a number
anyway, but I measured what happens when you do: correlating t01's drums against *themselves*
bar by bar gave −97.9 ms on one bar. So the tool refuses rather than inventing a figure. The
one pair where both methods worked, t01→t02, has them agreeing to 2.6 ms, which is my best
evidence that the tempo fix worked.

## M2 — Analysis and the feature summary

**Say this:** "The planner can't listen, so this stage turns each track into numbers: Beat
This gives beat and downbeat times, a chroma plus Krumhansl–Schmuckler method gives the key
as a Camelot code, and then I measure RMS energy per bar from the full mix and vocal and bass
activity per bar from the stems. All of it goes into one JSON per track with one row per bar,
so a decision like 'come in at bar 16 because that's where the bass starts' is a table lookup.
I report sections two ways — fixed 16-bar blocks as a fallback, plus boundaries detected from
energy jumps and bass start/stop snapped to the 8-bar grid — because I dropped msaf after
measuring that its boundaries hit the grid no better than chance."

**Q1 — Your key detection is only right 2 times out of 3. Why keep it?**
Because I measured what it would cost to act on it, rather than guessing. I built
`data/key_reference.csv` from published sources and compared: t01 and t04 exact, t02 wrong —
and not the usual ambiguity, but the *parallel* major, E major against a published E minor,
which differ in three of seven notes. Then I recomputed the compatibility table both ways and
found that one wrong key flips the verdict on **two of the three pairs, in both directions**:
it calls the best pair incompatible and the worst pair perfect. So `enforce_key_clash` stays
`false` — the key is reported to the LLM with a note saying it is unverified, and no rule
acts on it. Also, 67% is two out of three; it is not a rate I would quote on its own.

**Q2 — Why is tempo measured over 8 beats instead of between consecutive beats?**
Because Beat This writes times on a 20 ms grid. At 128 BPM a beat is 23.4 frames, so each
interval gets stored as 23 or 24, and the median of those reads 130.4 BPM — 1.9% too fast.
That is not theoretical: every one of my three tracks read exactly 130.43 BPM before I fixed
it. Measuring across 8 beats divides the rounding error by 8. And for the stretch ratio even
that is not good enough, which is why M4 fits a line through 25 downbeats instead.

**Q3 — Is your section detector actually any good?**
I do not know, and I say so in the output file itself. There are no human annotations to
check it against, so there is no precision or recall figure. I have exactly one confirmed
case: it marks t02's bar 16 at 30.1 s with reason "bass+energy", and the bass span measured
completely separately starts at 30.14 s — the same instant found two ways, and it is the bar
the LLM later chose. Against that, its output rate varies from 2 boundaries in 63 bars to 14
in 115, which is close to just reporting the snap grid back. That is why the fixed 16-bar
blocks are kept as the fallback rather than replaced.

## M3 — The LLM planner

**Say this:** "The model does not write the plan. It gets both tracks' per-bar feature
tables, the rules, and a list of cue points that are actually usable, and it returns six
fields: which downbeat to leave from, which to come in on, the length, the bass swap bar, the
vocal handover bar and a rationale. Deterministic code then expands that into the full plan,
reusing the baseline planner's own tempo fitting, LUFS matching and envelope building. If the
plan fails validation, the validator's own error messages go back to the model and it tries
again, three times, and after that it falls back to the baseline and records why."

**Q1 — Why not just have the model write the whole plan?**
Because gain envelopes are arithmetic, not judgement. A model writing eight envelopes by hand
will eventually put a breakpoint in the wrong place and get rejected for something that has
nothing to do with musical taste. Splitting it this way keeps the unreliable component as
small as possible — six numbers — and means the same decision always expands to the same
plan. The model does the part that needs judgement; ordinary code does the part that has to
be exactly right.

**Q2 — What did the LLM actually do better than the baseline?**
It closed a fault I had already measured. The baseline swaps the bass at the midpoint of the
transition, and on t01→t02 that was 15.1 s in — but t02's bassline does not start until
30.14 s, so the mix had essentially no low end for 15 seconds: −61.5 dBFS against −9.1 once
the bass arrives, a 52 dB hole. I put the per-bar `bass_active` flags in the prompt and a
warning naming that measured failure. The model moved the incoming cue to downbeat 16 — which
is exactly where t02's bass span starts — and swapped the bass at bar 0, so the low end never
drops out. That is the whole arc of the project in one result: measured in step 4, fed in as
a feature in step 6, fixed.

**Q3 — How do you know the retry and fallback actually work?**
Honestly: not from production. All three pairs were valid on the first attempt, so the retry
and fallback paths have **never** run against the real API, and I say that in
`PROGRESS_SUMMARY.md`. They are covered by 26 mocked tests — an invalid answer retried and the
second accepted, three failures falling back, exactly three attempts and no fourth, a timeout,
an arbitrary API error, malformed JSON, and the kill switch proving no call is made at all.
What I *can* point at from production is that running it found two real bugs the mocked tests
could not: a cue the model invented that crossed a gap between two separated regions, and a
bug in `gain_at` at bar 0 that only appeared because the model chose a shape the baseline
never produces.

## M4 — The validator and the baseline

**Say this:** "The baseline planner is the control condition: it mixes out of the last stable
sixteen bars into the first stable bars, matches loudness with LUFS, and swaps the bass at the
midpoint — deliberately simple, so when something sounds wrong it is obvious why. The
validator is the referee: it reads a plan from either planner and checks it against
`rules.yaml`, which is the single source of truth that `config.py` reads at import, and it
returns a list of plain-language errors instead of raising, because at M3 those errors go
straight back to the model. Most of its test file is deliberately broken plans, because a
validator that always passes is worse than no validator."

**Q1 — What is the "stable downbeat" rule and why did you need it?**
A downbeat only qualifies as a cue if every bar in the window around it is within 10% of the
median bar length. I did not invent it defensively — it moved two of my cues, and when I went
to find out why, both reasons were real. t01's beat grid has a **6.62 second gap** near the
start where the median bar is 1.88 s, so without the rule a transition would have run straight
through a hole. And t02's final bar is truncated to **0.94 s**, half a bar, which would have
been included in the outgoing cue. The rule moved t01's cue to downbeat 3 and t02's from 183
to 182, and both plans on disk show exactly that.

**Q2 — You added a tolerance to the BPM band. Isn't that moving the goalposts?**
It is the thing I was most careful about. My fitted tempos are 128.0268 and 128.0167 — a few
hundredths above a ceiling I had written by hand as a round number, so the validator rejected
two of three plans and it was right to. What I did **not** do was edit 128 to 129. I added a
separately named quantity, `bpm_band_tolerance: 0.5`, with the reasoning written next to it in
the file and a dated entry in the log. The nominal band is unchanged and the error message
still quotes "120–128" and names the tolerance. 0.5 BPM is 0.4% at 128, more than ten times
smaller than the 6% gap limit that actually decides whether two tracks can mix, so it cannot
admit a pair that does not belong — and a test asserts exactly that ratio. The boundary still
bites: 128.4 is accepted, 128.6 is rejected.

**Q3 — How do you know the validator does not just always pass?**
Two ways. First, most of `tests/test_validate.py` is deliberately broken plans — a 12-bar
transition, a cue half a bar off the grid, both vocals up, both basses at full gain, a gain of
1.5, a negative gain, a `level_gain` above 1, too wide a tempo gap, a tempo out of band, a
stretch ratio that contradicts its own tempos, and a missing field — and every one must be
rejected with a message naming the problem. Second, it rejected my own real plans twice: once
on the BPM boundary, which led to a documented decision, and once when it caught that I was
sampling bar 16 of a 16-bar transition, which is one bar past the end. There is also a rule I
am careful about: if a check cannot be run — no downbeat data, say — it returns the string
"This rule was skipped, not passed", because silently passing an unchecked rule would be the
worst possible outcome.

## The three things worth saying about the project as a whole

1. **Nothing in it is faked.** Every stage that is not built raises `NotImplementedError` —
   there is exactly one left, and it is a script that is explicitly out of scope. The
   validator rejects real plans. The LLM makes real API calls, logged with token counts.
2. **The interesting findings all came from measuring, not from reading.** The 130.43 BPM
   rounding bug, the 179 ms drift from a coarse tempo, pedalboard's 0.12% stretch error, the
   52 dB bass hole, the 14 dB loudness gap, msaf being no better than chance, and the key
   error flipping two of three verdicts — none of those were visible without measuring.
3. **The biggest gap is honest and stated everywhere.** Nothing has been listened to. Every
   judgement in the project is from numbers, and the nine mixes in `outputs/mixes/` are still
   waiting.

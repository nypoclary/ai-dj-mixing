# Progress summary — AI-Driven DJ Mixing System

Prototype v0. Date: 12 November 2026. All figures below are measured on this machine
(Windows 11, Python 3.11, CPU only) and are reproducible with the commands given.

---

## 1. Milestone status

| Milestone | Status | Evidence |
|---|---|---|
| **M1** — environment spike and crude end-to-end run | **DONE** | `check_env.py` → PASS. 5 separated stem regions (957 MB) in `data/cache/stems/`. 6 rendered WAVs in `outputs/mixes/`, every one at exactly −1.000 dBFS. Two tracks in, one WAV out, for all 3 pairs. |
| **M2** — analysis modules and feature summary | **DONE** | Beats, downbeats, tempo, key, per-bar energy, vocal activity, bass activity and sections all built and tested. 3 bar-indexed JSON summaries in `outputs/features/`. Key now **verified** against published keys (`data/key_reference.csv`, `check_keys.py`): **2 of 3 correct**, one real parallel-major error on t02. Sections are now **detected** from per-bar energy and bass changes, snapped to the 8-bar grid, with the fixed 16-bar blocks kept as the fallback. See §3. |
| **M3** — LLM planner | **DONE** | Real API calls to `gpt-5.6-luna` via the OpenAI Responses API with a strict JSON schema. All 3 pairs planned and rendered; every one valid on the **first attempt**, 0 retries, 0 fallbacks. 3 calls, 7.8–14.0 s each, **~$0.069 estimated**. Logged in `outputs/qa/llm_log.csv`. Retry and fallback paths covered by 26 mocked tests (no network in the suite). |
| **M4** — validator and baseline | **DONE** | `rules.yaml` is live (`version: 1, status: live`) and is the single source of truth: `config.py` reads it, the baseline planner uses those values, and `validate.py` checks against them. **All 3 baseline plans validate** (after the §5.6 decision). 5 deliberately bad plans are all rejected. |

**Renderer** (part of M1): built, with time-stretch on the incoming track only, per-stem
gain envelopes, click-free instant steps, −1 dBFS normalisation, and a beat alignment
check. Determinism is tested by SHA-1 of the output bytes.

---

## 2. Test count

| | Before the M2 close | After |
|---|---|---|
| Tests | **237 passed, 0 skipped** | **257 passed, 0 skipped** |

Growth across the whole prototype: 14 (end of week 1) → 36 → 117 → 148 → 211 → 237 → **257**.

The 20 new tests are all in `tests/test_analyze.py`: 6 on relatives vs parallels and what a
wrong key costs on the Camelot wheel, 14 on boundary detection (all synthetic bar grids — no
audio, so they run in milliseconds and assert exact bar numbers).

Earlier: `tests/test_analyze.py` (key, energy, structure),
`tests/test_validate.py` (the rules) and `tests/test_llm.py` (the planner, fully mocked).
No test is skipped and none is a placeholder. **The suite makes no network calls**: the
LLM tests use a fake client, so they need no API key and cost nothing.

Reproduce: `python -m pytest`

---

## 3. Key verification and section detection (the M2 close)

### 3.1 Detected key against published key

Published keys are written down in `data/key_reference.csv`, one row per track, with the
source named. The comparison is `scripts/check_keys.py`.

**What counts as correct.** An exact match, **or the relative major/minor**. Two keys are
relatives when they share a Camelot *number* (9A and 9B): they contain exactly the same
seven notes, so a chroma-based method genuinely cannot separate them — the evidence it
looks at is identical for both. Counting that as correct measures what the method can
actually be asked to do. A **parallel** major/minor (E major against E minor) is a
different thing and is **not** counted as correct: those share a tonic but differ in three
of their seven notes, so the chroma really is different and the detector had the evidence
it needed.

| Track | Artist — title | Detected | Published | Sources | Verdict |
|---|---|---|---|---|---|
| t01 | Calvin Harris — Feel So Close | G major (9B) | G major (9B); E minor (9A) also listed | karaoke-version.com; songs.klang.io (**2**) | **EXACT** |
| t02 | deadmau5 — Fifths | E major (12B) | **E minor (9A)** | Promo Only database, Mixmeister key (**1**) | **PARALLEL ERROR** |
| t04 | Avicii — Levels | E major (12B) | E major (12B) | mixgraph.io; AcousticBrainz (**2**) | **EXACT** |

**Accuracy: 2 of 3 (67%)**, counting the relative major/minor as correct.

Confidence is the **gap between the winner and the runner-up**, not the winner's own
correlation: 0.2102 (t01), 0.1715 (t02), 0.1096 (t04). It is reported that way on purpose —
a track can match a key at 0.85 and another at 0.84, which is a high score but nearly a coin
toss. In all three cases the runner-up is the relative minor (G major/E minor, E major/C#
minor), which is the classic ambiguity of this method, and the small gaps say so honestly.

### 3.2 The Fifths finding

t02 is detected as **E major (12B)** against a published **E minor (9A)**. The two keys share
a tonic, so this is the parallel pair, not the relative pair — it is **a real detection
error, not the usual chroma ambiguity**. On the Camelot wheel it costs **4 out of a possible
7**: three hours plus a mode difference.

Note the detector's own runner-up for t02 was **C# minor**, not E minor, so the correct answer
was not even second on its list.

Two honest caveats. First, the reference for t02 is a **single source**, so the published key
is itself uncertain; t01 and t04 each have two sources that agree. Second, the track is called
*Fifths* and is built on a stacked-fifths figure, which is exactly the kind of harmony that
gives a weak third — the one note that separates major from minor. That is a plausible reason
for the failure, but it is a hypothesis, not something measured here.

### 3.3 What the wrong key costs: the clash table, both ways

Clash = hour distance round the Camelot wheel + 1 if the modes differ. 0 means the same key,
≤ 1 mixes cleanly.

| Pair | Detected | Clash | OK? | Published | Clash | OK? | Same verdict? |
|---|---|---|---|---|---|---|---|
| t01 → t02 | 9B → 12B | 3 | no | 9B → 9A | **1** | **yes** | **NO** |
| t02 → t04 | 12B → 12B | **0** | **yes** | 9A → 12B | **4** | no | **NO** |
| t04 → t01 | 12B → 9B | 3 | no | 12B → 9B | 3 | no | yes |

**One wrong key flips the verdict on 2 of the 3 pairs — and flips it in both directions.**
t01 → t02 is actually the *best* pair of the three (relative major/minor, clash 1) and the
detected keys call it incompatible. t02 → t04 looks like a perfect match (clash 0) and is
really the worst of the three (clash 4). A rule acting on these numbers would reject a good
mix and wave through a bad one.

`enforce_key_clash` therefore **stays `false`** in `rules.yaml`. That was already the setting;
this measurement is the first actual evidence for it rather than a precaution.

### 3.4 Section detection

`analyze/structure.detect_boundaries()` marks a bar as a section boundary when the full-mix
energy jumps by **≥ 3 dB** against the previous bar, or when the **bassline starts or stops**.
Candidates are then **snapped to the 8-bar grid** measured from the region's first bar,
because house and EDM change on 8- and 16-bar phrases; snapping also collapses several nearby
candidates into one boundary with a merged reason.

This does **not** replace the fixed 16-bar blocks. Both are written to every feature summary:
the fixed grid is the fallback and is only ever an assumption about phrase *length*, while the
detected boundaries try to say where a section actually *starts*.

| Track | Region | Bars | Boundaries found | At bar (reason) |
|---|---|---|---|---|
| t01 | 0–120 s | 50 | 5 | 0 (bass+energy), 8 (energy), 16 (energy), 24 (bass+energy), 32 (bass) |
| t01 | 126–246 s | 62 | 5 | 62 (bass+energy), 78 (bass), 86 (bass+energy), 94 (bass), 110 (bass+energy) |
| t02 | 0–120 s | 63 | 2 | **16 (bass+energy)**, 48 (energy) |
| t02 | 259–379 s | 60 | 2 | 187 (bass), 195 (energy) |
| t04 | 0–198 s | 115 | 14 | 0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 112 |

**t02 bar 16 is detected.** This was the specific thing to check, because bar 16 is where
*Fifths* brings its bassline in, and it is the bar the LLM planner chose as its incoming cue
to close the 15-second bass hole (§5.7). The detector marks it at **30.1 s** with reason
`bass+energy`, and the independently measured bass span for that region starts at **30.14 s** —
the same instant, found two different ways.

**The output rate varies a lot by track**, and that is worth stating plainly: t02's first
region gets 2 boundaries in 63 bars, while t04 gets 14 in 115 bars, which is roughly one every
8 bars — at that density the detector is close to simply reporting the snap grid back. *Levels*
genuinely is a busy arrangement, but nothing here distinguishes "busy track" from "detector
firing too often", because there are **no human annotations to check against**.

Reproduce: `python scripts/make_features.py --all` then `python scripts/check_keys.py`

---

## 4. Validator results

### The three baseline plans

| Plan | Result | Detail |
|---|---|---|
| `t01_to_t02` | **VALID** | 0 errors |
| `t02_to_t04` | **VALID** | 0 errors |
| `t04_to_t01` | **VALID** | 0 errors |

All three pass **after** a documented decision to add a ±0.5 BPM measurement tolerance to
the band. Before that decision, two of the three failed on a rounding boundary. See §5.6
— the finding and the reasoning are kept, because the sequence (measure precisely → hit a
boundary → decide deliberately) is the evidence, not an embarrassment to tidy away.

### The five bad plans — all rejected

| # | Broken plan | Rejected with |
|---|---|---|
| 1 | transition length 12 bars | "Transition length 12 bars is not allowed; use 8, 16 or 32 bars." |
| 2 | cue half a bar off the grid | "outgoing cue for tA is … ms from the nearest downbeat … A transition must start exactly on a downbeat." |
| 3 | both tracks' vocals up at once | "Both tracks' vocals are audible at bar … Two voices at once is the most obvious mistake in a mix." |
| 4 | both bass stems at full gain | "Both bass stems are at full gain at bar … Two basslines at once fight each other and sound muddy." |
| 5 | a gain of 1.5 | "outgoing drums gain is 1.5 at bar 0, outside the allowed range 0.0 to 1.0." |

Further rules also tested: negative gain, `level_gain` above 1, tempo gap too wide, tempo
outside the band, a stretch ratio that does not match the two tempos, and a missing field.

One test proves the rules file really is the single source of truth: editing
`allowed_lengths_bars` in `rules.yaml` to exclude 16 makes a previously valid 16-bar plan
fail. Another proves a rule that **cannot** be checked is reported as *skipped*, not
silently passed.

Reproduce: `python -m pytest tests/test_validate.py -v`

---

## 5. Key findings, with numbers

### 5.1 The tempo estimate was too coarse to time-stretch with

Beat This writes beat times on a **20 ms grid**, and the tempo was taken as the median of
8-beat spans, which quantises it to roughly **±0.35 BPM**. Fine for QA, far too coarse for
a stretch ratio, because the error multiplies by every bar that passes.

| Pair | Ratio used | True ratio | Error | Drift over 16 bars |
|---|---|---|---|---|
| t01→t02 | 1.000000 | 0.999739 | −0.03% | 0 ms |
| t02→t04 | 1.010638 | 1.016134 | **+0.54%** | **179 ms** |
| t04→t01 | 0.989474 | 0.984478 | **−0.50%** | **141 ms** |

179 ms is about a third of a beat — a train wreck. **Fix:** a least-squares line fitted
through the downbeats, taking its slope as the bar length. It must be **local**: fitted
over whole tracks the residual std is 549 / 67 / **2536** ms, because one missing downbeat
bends the line. Fitted over the transition window (already checked regular) it is
**5.4–8.8 ms**, exactly the ±10 ms the 20 ms grid predicts.

After the fix: drift at the end of the transition is **−7.6 / +17.5 / +15.1 ms**.

### 5.2 pedalboard's default time-stretch engine drifts

Measured with a synthetic click track of impulses one bar apart:

| Setting | Rate error | Drift over 16 bars |
|---|---|---|
| `high_quality=True` (**pedalboard's default**) | **−0.12%** | ~36 ms |
| `high_quality=False` | +0.003% | ~0.05 ms |

The default stretches 0.12% further than asked — a linear −2.226 ms per bar, −51 ms after
45 s. **Verified against a `stretch_factor=1.0` control, which gave exactly 0.000 ms/bar**,
so it is the engine, not the measurement. `transient_mode` and `preserve_formants` changed
nothing; only `high_quality` did. Now pinned to `False` in `config.py`.

### 5.3 LUFS and RMS disagree about which track is louder

Level matching uses integrated LUFS, measured over the exact span each track plays.

| Pair | LUFS difference | RMS difference | Disagreement |
|---|---|---|---|
| t01→t02 | 9.25 LU | 12.32 dB | 3.07 dB |
| t02→t04 | **0.13 LU** | **1.69 dB** | 1.56 dB |
| t04→t01 | 13.78 LU | 14.60 dB | 0.82 dB |

On **t02→t04 the two methods disagree about which track is louder**: RMS says t02 is
1.69 dB louder and would pull it down to 0.82; LUFS says they are level and leaves them
alone. RMS counts raw energy, so a bass-heavy track reads loud without sounding loud.

### 5.4 The level matching works — naive vs baseline

Integrated LUFS per 10-second segment across `t01→t02`:

| | seg 1 | 2 | 3 | 4 | 5 | 6 | start→end |
|---|---|---|---|---|---|---|---|
| **baseline** | −12.6 | −13.8 | −15.5 | −16.1 | −13.2 | −11.6 | **+1.0 LU** |
| **naive** | −18.6 | −19.9 | −18.6 | −14.3 | −10.1 | **−8.5** | **+10.1 LU** |

The naive crossfade climbs **10.1 LU** from start to finish — t02 simply arrives much
louder. The baseline ends within **1.0 LU** of where it started. (The baseline's dip in
segments 3–4 is the bass hole in §5.5, which this measurement independently picks up.)

### 5.5 The bass hole — a genuine fault in the baseline planner

The baseline hands the bass over instantly at the midpoint of the transition. On
`t01→t02` that happens **15.12 s** in, but **t02's bassline does not start until 30.14 s**
(its track bar 16).

| | level |
|---|---|
| t02 bass during the hole (transition bars 8–15) | **−61.6 dBFS** |
| t02 bass once it starts (bar 16) | **−9.1 dBFS** |
| **jump** | **52.5 dB**, after **15.0 s** with almost no bass |

Measured on the bass **stem**; a measurement on the full mix gives a smaller figure because
other stems partly fill the gap. Either way the mix loses its low end for 15 seconds.

**The planner was deliberately not changed.** The fix is for the planner to choose a cue
where the incoming bass is already playing — which is exactly what the new per-bar
`bass_active` feature now makes possible, and exactly the kind of judgement the LLM planner
is meant to make in M3.

### 5.6 The BPM band met a measurement boundary — and a decision was taken

The precise fitted tempos are **t02 = 128.0268 BPM** and **t01 = 128.0167 BPM** in the
relevant windows: both a few hundredths above the 128 ceiling. `fold_tempo` correctly
refused, since halving gives ~64 and doubling ~256, neither in band. **Two of the three
baseline plans were rejected by the validator.**

The validator was behaving exactly as specified. The clash was between a **nominal**
project constraint ("120–128 BPM house/EDM"), written by hand as a round number, and a
**measured** tempo that now carries four decimal places of precision — precision the band
was never written to accommodate. Both tracks are unambiguously 128 BPM house records.

**Decision taken 12 November 2026: add a ±0.5 BPM measurement tolerance to the band.**
It lives in `rules.yaml` as `bpm_band_tolerance`, with the reasoning written beside it.

- The **nominal band is unchanged** at 120–128 and is still what the project claims. The
  tolerance is a separate, named quantity, not a quietly edited threshold.
- 0.5 BPM is **0.4% at 128 BPM**, far below the **6%** tempo-gap limit that actually
  decides whether two tracks can be mixed. It cannot admit a pair that does not belong in
  the project; it only stops a round edge from rejecting a track for being measured well.
- The boundary still bites where it should: 128.4 BPM is accepted, **128.6 is rejected**,
  119.4 is rejected, 100 is rejected. Six tests pin this down, including one asserting the
  tolerance stays an order of magnitude below the gap limit.

All three plans now validate with zero errors. The rejection is kept in this document
because the sequence — measure precisely, hit a boundary, decide deliberately, write the
reason down — is itself the evidence of method.

---

## 5.7 The LLM planner solved the bass hole

The measured comparison on `t01→t02`, on the **bass stem** of the incoming track:

| | incoming cue | bass swap | bars after the swap with no incoming bass | hole |
|---|---|---|---|---|
| **baseline** | downbeat 0 | transition bar 8 | **8 of 8** | **15.0 s at −61.5 dBFS** |
| **LLM** | downbeat 16 | transition bar 0 | **0 of 16** | **none**, bass present at −9.1 dBFS |

The model was told in the prompt that the bass swap must not happen before the incoming
track's bass is active, and was given the per-bar `bass_active` flags. It moved the
incoming cue from downbeat 0 to downbeat 16 — where t02's bassline actually starts — and
then swapped the bass at bar 0, so the low end never drops out. Its own rationale says so:

> "Enter incoming bar 16 at its phrase boundary, where bass begins immediately; swapping
> bass at bar 0 avoids any low-end gap, and neither track has vocals during the transition."

This is the clearest result in the project: a fault found by measurement in step 4, fed to
the planner as a feature plus a prompt instruction in step 6, and fixed.

---

## 5.8 What the LLM is and is not asked to do

The model does **not** write the plan. It returns a compact decision — outgoing cue,
incoming cue, length, bass swap bar, vocal handover bar, rationale — and deterministic code
expands that into the full schema, reusing the baseline planner's own functions for tempo
fitting, LUFS matching and envelope construction.

The reason is reliability. Gain envelopes are arithmetic; a model writing them by hand will
eventually get a breakpoint wrong and be rejected for something that has nothing to do with
musical judgement. This way the model does the part that needs judgement (where in the music
to mix) and ordinary code does the part that must be exactly right.

**Variability.** This model has no temperature control, so the same inputs can give
different decisions between runs. Across three runs of `t01→t02` the model chose incoming
cue 16 twice and outgoing cue 16, 32 and 66 on different runs — all valid, all avoiding the
bass hole. **The saved plan files in `plans/llm/` are the reproducible record**; re-running
`plan_llm.py` may produce different plans. Rendering is fully deterministic given a plan.

**One real failure, caught and fixed.** On an early run the model chose a cue (downbeat 32
of t01) that was *not* in the candidate list it was given — it followed its "prefer
multiples of 16" heuristic over the explicit list. The span crossed the gap between t01's
two separated regions, so the renderer could not read it. `validate.py` passed it, because
which audio happens to be separated is not a musical rule. The fix was to add the
stem-region check to the planner's validation step, so it reaches the model as a retryable
error instead of crashing the renderer.

---

## 6. Known limitations and unfinished work

### Not built (raises `NotImplementedError`)
- `scripts/spike_one_track.py` — not part of v0; the per-stage scripts cover everything.

### Deliberate prototype limitations
- **Only the transition regions are separated** (last ~2 min outgoing, first ~2 min
  incoming). Beats still come from the full-mix WAV. On this track set the saving is 18%
  (678 s vs 824 s), but the point is that cost now scales with transition length, not
  track length.
- **Sections are detected crudely, and unchecked.** Boundaries now come from per-bar
  energy jumps and bass start/stop, snapped to the 8-bar grid (§3.4), with the fixed 16-bar
  blocks kept as the fallback. **Nothing is checked against human annotations**, so there is
  no precision or recall figure for them — only the single confirmed case of t02 bar 16, and
  the observation that the output rate varies from 2 boundaries in 63 bars to 14 in 115.
  msaf was dropped earlier on evidence: its boundaries hit the 16-bar grid 0.0–0.222 of the
  time against a 0.1875 chance baseline (`outputs/qa/msaf_qa.csv`, 6 rows).
- **Loudness is measured on the full mix, not the stems**, while the renderer plays stems
  through gain envelopes. Good enough to remove a 13.8 LU difference; not exact.
- **t03 (Strobe) is excluded**: its intro and outro downbeats are unreliable.
- The baseline planner uses tempo and loudness only. Key is detected and now verified,
  but still **not used** by any planner, and `enforce_key_clash` stays `false` (§3.3).
- **The key reference for t02 rests on a single source** (Promo Only / Mixmeister). t01 and
  t04 each have two independent sources that agree. A second source for *Fifths* would make
  the 2-of-3 accuracy figure firmer; as it stands one third of the ground truth is unconfirmed.
- **The reference set is 3 tracks.** "67% accuracy" is two correct answers out of three, not
  a rate that would survive being quoted on its own.

### Measured but unresolved
- **A constant +21.0 ms cue offset on t01→t02.** Not drift (drift is only −5.0 ms across
  the transition) — the two cue downbeats are not on the same musical instant, because each
  is up to 10 ms off on the 20 ms grid. Fixing it needs sub-grid cue refinement.
- **2 of 3 pairs could not have their alignment measured automatically.** Second-half
  correlation was 0.46/−0.02 and 0.42/0.23 against a 0.25 threshold: the drum patterns are
  too different. The tool reports "CHECK BY EAR" rather than inventing a number.
- **t02's key is detected wrong**, as the parallel major (E major against a published
  E minor), and it flips the compatibility verdict on 2 of the 3 pairs (§3.2, §3.3). Not
  fixed: the detector is chroma plus Krumhansl–Schmuckler, and a stronger method was out of
  scope for v0. The cost is contained because no rule acts on key.
- **t04's downbeats are REVIEW, not PASS**, with Beat This (76% of bars have 4 beats with
  `final0`, 88% with `final2`; librosa passes at 100%). Its tempo is correct (126.32 vs a
  guess of 126). Carried forward deliberately.
- ~~The BPM band failure~~ — resolved 12 November 2026 by a documented ±0.5 BPM
  tolerance (§5.6). All three plans now validate.

### Not verified by ear
**Nothing has been listened to yet.** Every judgement in this document is from numbers.
Six mixes are waiting in `outputs/mixes/`, and the click-track overlays from week 1 are
still unheard. This is the single largest gap in the evidence.

### LLM planner caveats
- **No retry or fallback has been exercised against the real API** — all three pairs were
  valid first time. Those paths are covered by mocked tests only.
- The model has **no temperature control**, so plans vary between runs (§5.8).
- Cost is an **estimate** from hand-entered prices in `config.py`, not a bill.
- The key is in `.env` and is never printed, logged or copied. The log records the model
  name and token counts only.

### Not started
- Style profiles, the web UI, automatic critic checks, the Strobe fix, an 8-pair
  evaluation, and the listening test.
- Nothing is committed to git; there is no remote.

---

## 7. How to reproduce everything

```
python scripts/check_env.py            # environment
python -m pytest                       # 257 tests
python scripts/separate_all.py --all   # stems (~8 min, cached)
python scripts/make_plan.py --all --check
python scripts/render_plan.py --all    # mixes + outputs/qa/alignment.csv
python scripts/render_naive.py --all   # the comparison mixes
python scripts/make_features.py --all  # outputs/features/*.json
python scripts/check_keys.py           # detected keys vs data/key_reference.csv
python scripts/plan_llm.py --all       # LLM plans + outputs/qa/llm_log.csv  (COSTS MONEY)
python scripts/render_plan.py --dir plans/llm --csv outputs/qa/alignment_llm.csv
```

`plan_llm.py` is the only command that calls the API. With `LLM_ENABLED=false` in `.env`,
or with no key, it makes **no call at all** and falls back to the baseline.

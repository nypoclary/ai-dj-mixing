# AI DJ Mixing: drum and bass

An app that takes two **drum and bass** songs and mixes the first into the second. An LLM decides
where and how to mix, ordinary code checks the plan and makes the audio, and you can compare the
result with two versions made without AI.

Solo university project for CSC493 Intelligent Systems and Applications.

> **This project changed genre.** It started with house and EDM at 120-128 BPM. The finished app is
> made **only for drum and bass (D&B) at 170-178 BPM**. It refuses house and other EDM at other
> tempos. See [Why drum and bass?](#why-drum-and-bass)

## Contents
[Why drum and bass?](#why-drum-and-bass) ·
[Which songs work](#which-songs-work) ·
[How it works](#how-it-works) ·
[Three versions](#three-versions-of-every-mix) ·
[Mixing rules](#the-drum-and-bass-rules) ·
[Results](#results-so-far) ·
[Limits](#limits) ·
[Setup](#setup) ·
[Using the app](#using-the-app) ·
[The earlier house version](#the-earlier-house-version) ·
[Files](#files)

## Why drum and bass?

The first plan, shown in the progress slides of 12 November 2026, was house and EDM. Drum and bass
was listed there as **out of scope**, because its rhythm is harder for a computer to follow. The
focus changed on 25 December 2026.

**The reason: knowledge.** Drum and bass is the genre I know, and the friends who judge the mixes know
it best. Only listeners can say if a mix sounds good, so the project needs a genre that its
listeners really understand.

What changed with it:

| | First plan (house / EDM) | The app now (drum and bass) |
|---|---|---|
| Tempo | 120-128 BPM | **170-178 BPM** |
| Drum and bass | Out of scope | **The only genre** |
| Finding the beat | The beat tracker's result | The tracker often switches between 87 and 174 BPM on D&B, so the beat grid is **repaired**, or found from the **drum hits** |
| What a mix is built around | A 16-bar blend | The **drop**, where full drums and bassline arrive together |
| Length of a transition | Usually 16 bars | 16 or 32 bars |
| Length of a mix | About 1 minute | Up to about 2.5 minutes, so you hear the songs before and after the mix |
| Stem separation | Only around the transition | The whole song |
| What the LLM decides | 6 things in one answer | 4 choices, each with its own reason |
| Rule-based baseline | My own rules | Based on a **published D&B method** (Vande Veire & De Bie, 2018) |
| Interface | Planned | **Built:** drop two songs on a page, then listen and compare |

What stayed the same: the goal (a mixing decision you can **see and check**, not a hidden step), the
steps split, analyze, plan, check and render, and only the incoming song being stretched to match.

## Which songs work

A song is accepted when it has:
- drum and bass in 4/4, with **one steady tempo between 170 and 178 BPM**
- a beat grid the program can confirm, from the beat tracker or from the drum hits
- enough music before and after a drop

If the tempo changes during a song, only the steady part is used.

| Song | Result |
|---|---|
| Drum and bass, 170-178 BPM | Works, if it also meets the list above |
| House and other EDM outside 170-178 BPM | **Refused**, with the reason. All 4 house songs of the first version were tested and refused |
| Songs whose tempo keeps changing | **Refused**, or only the steady part is used |
| Another genre that happens to be at 170-178 BPM | Not tested. The program checks tempo and beat, not genre |

**The order matters.** A song can work as the first song and not as the second. The app tells you
when only the other order works.

## How it works

```mermaid
flowchart TD
    A[Two drum and bass songs] --> B[Split into 4 stems<br/>drums, bass, vocals, other]
    B --> C[Analyze<br/>steady beat grid, beat 1, 16-bar phrases, drops]
    C --> D[Baseline<br/>fixed rules from a paper]
    C --> E[LLM<br/>4 choices with reasons]
    E --> F{Rule check}
    F -->|"rule broken: try again, up to 4 tries"| E
    F -->|"passed"| G[Render the audio]
    D --> G
    D --> N[Naive<br/>same mix points, plain crossfade]
    N --> H
    G --> H[Compare in the player]
```

1. **Split.** Demucs separates each song into drums, bass, vocals and other.
2. **Analyze.** Beat This finds the beats. The program turns them into one steady grid, estimates
   beat 1, and finds the phrases, the drops, and the bars where bass, drums and vocals play.
3. **Plan.** The LLM (`gpt-5.6-luna`) gets these numbers as text. It never hears the audio. It chooses:
   where to leave the first song, where to enter the second, how long the transition is, and when the
   bass switches. It gives a reason for each choice.
4. **Check.** Ordinary code builds the full plan and checks it against the rules. If a rule is broken,
   the LLM gets the message and tries again.
5. **Render.** Code matches tempo and loudness and mixes the stems. The peak stays at or below -1 dBFS.

Only step 3 uses an LLM. Every plan is a readable JSON file in `plans/`.

## Three versions of every mix

| | Naive | Baseline | LLM |
|---|---|---|---|
| Mix points and length | Copied from the baseline | Fixed rules | **The LLM chooses** |
| Uses the 4 stems | No, whole songs | Yes | Yes |
| Bass | Both basslines overlap | Switches on the drop | **The LLM chooses when** |
| Matches the tempo | Yes | Yes | Yes |
| Matches loudness | No | Yes | Yes |

- **Naive against baseline** shows what stems, a bass switch and loudness matching add.
- **Baseline against LLM** shows if the LLM decides better than fixed rules.

The **baseline** follows the "rolling transition": the new song starts 16 bars before one of its drops,
the bass switches on that drop, and the old song fades out over the next 16 bars. The LLM is never
shown the baseline's plan.

## The drum and bass rules

All of them are in [`rules_dnb.yaml`](rules_dnb.yaml). They are still marked provisional there.

- Transitions start and end on a 16-bar line in both songs, and last 16 or 32 bars.
- Only one bassline at a time, so no double drops. This is a simplification: real D&B DJs use them.
- The bass switches on an 8-bar line, counted from the start of the transition.
- Vocals of the two songs never overlap.
- At most 8 bars without a bassline as a build-up to the drop, and at most 2 bars anywhere else.
- At most 6% difference in tempo. Only the incoming song is stretched, by one constant amount.

The baseline may break the low-end rule, because the paper has no such rule. The mix is then still
made, and the player shows which rule was broken. [`notes/REFERENCES.md`](notes/REFERENCES.md)
compares every rule with published sources.

## Results so far

**Blind listening (night of 27 to 28 December 2026).** Five people took part without knowing
which version was the LLM's: two who know DJing and heard every pair, and three who are interested in DJing.
- All five preferred the **LLM over the baseline where the grid fit is 90% or more**. The grid fit is the
  "% fit" that the player shows for each song.
- The two who know DJing said the **order of the songs** matters too.

This is a promising sign, not proof: five listeners, only two of them with DJ knowledge, and
three pairs where both songs have a fit of 90% or more. The first plan was 6 to 8 listeners.

**LLM plans.** The LLM has answered for 15 pairs from 8 songs. 10 plans passed every rule on the first
try and 4 on the second. For 1 pair, all four tries broke a rule. For 1 pair (Feel The Vibration into
Wide Awake) the LLM chose exactly the same mix as the baseline. All D&B calls together cost about
$0.27 (an estimate from the token counts).

## Limits

- Only drum and bass at 170-178 BPM.
- One transition between two songs, not a full DJ set, and not live.
- The app says if an order **can** be mixed, not which order sounds **better**.
- Beat 1 and the drops are found automatically and can be wrong. No expert has confirmed beat 1 yet.
- Passing the rule check does not mean that a mix sounds good.
- Some limits for accepting a song were adjusted after seeing songs that were refused.
- Tested on one Windows computer without a graphics card.

## Setup

Tested on **Windows 11, Python 3.11, CPU only**. Run all commands from the project folder.

### 1. Install the programs (once per computer)

| Program | Why | How (Windows) |
|---|---|---|
| Python 3.11 | The pinned versions were tested on 3.11 only | [python.org](https://www.python.org/downloads/) 3.11.x, or `uv python install 3.11` |
| ffmpeg | Converts songs to WAV | `winget install Gyan.FFmpeg` |
| Node.js 22 | Builds the app's page the first time | [nodejs.org](https://nodejs.org/en/download) 22.x, or `winget install OpenJS.NodeJS.22` |
| git | Copies the repository | `winget install Git.Git` |

A C++ compiler and the Rubber Band program are **not** needed.

### 2. Install the Python libraries
```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip uninstall -y enum34
```
With uv, use `uv venv --python 3.11 --seed .venv` for the first line. The last line removes an old
package that is not needed, so `pip check` may then say that msaf misses it. That is expected.

### 3. Check the installation
```
python scripts/check_env.py
```
It should end with `RESULT: PASS`. Two warnings are expected: `torch pair` (a deliberate combination)
and `rubberband` (not needed). The first run downloads the beat model (about 78 MB).

### 4. Add an OpenAI key (only for the LLM version)
Copy `.env.example` to `.env` and write your key after `OPENAI_API_KEY=`. The `.env` file is never
uploaded to git. Without a key, the naive and baseline versions still work.

### 5. Run the tests
```
python -m pytest
cd webapp
npm ci
npm test
```
467 Python tests and 14 page tests passed on 28 December 2026. No test calls the LLM.

**Not on Windows?** Not tested. On macOS, change `torch==2.14.1+cpu` and `torchaudio==2.11.0+cpu` in
`requirements.txt` to the same versions without `+cpu`.

## Using the app

```
python scripts/run_app.py
```
It opens http://127.0.0.1:8010 and only answers on your own computer. Stop it with Ctrl+C.

1. **Drop two drum and bass songs** on the page. The left one plays first.
2. Press **Mix them**. A new song takes about 3 minutes to analyze the first time.
3. **Listen and compare** the three versions in the player.

Good to know:
- **The LLM version costs money.** It is about $0.01 per try and never more than $0.35 per pair. Untick
  "Make the LLM version too (paid)" to leave it out. Song titles and measured numbers are sent to
  OpenAI, **never the audio**.
- **The beat is found automatically.** Tick "Let me check the beat first" to hear it with clicks and
  mark a drop yourself.
- **"No mix was made"** tells you why. Try the other order, mark the drops yourself, or use other songs.
- **Previous mixes** lists every saved pair, to open or to download as WAV.
- The player shows waveforms or stem volumes, the LLM's reasons, the baseline's rules and every warning.
- Saved plans and mixes are never overwritten.

Songs, stems and mixes stay on your computer and are **not in this repository**. Use music you own.

### From the command line
```
python scripts/mix_two.py "data/tracks/Song A.mp3" "data/tracks/Song B.mp3"
```
This makes the baseline and naive mixes and opens the player. It never calls the LLM. It plays each new
song with clicks first; `--yes` skips that. Songs from the list work too: `python scripts/mix_two.py dnb1 dnb4`.

## The earlier house version

The house prototype (v0, finished in November 2026) is still in this repository, because the D&B version
was built on it and reuses its separation, renderer and basic checks. **It is not part of the app.** It
runs only from the command line, for the house songs in `data/tracks.csv`, with its own rules in
[`rules.yaml`](rules.yaml):

```
python scripts/convert_to_wav.py        # songs in data/tracks/ to WAV
python scripts/beat_qa.py               # find and check the beats
python scripts/separate_all.py          # stems around the transitions
python scripts/make_features.py --all   # measurements per bar
python scripts/make_plan.py --all       # baseline plans
python scripts/render_plan.py --all     # mixes from those plans
python scripts/plan_llm.py --all        # LLM plans (paid)
```

These commands write over the saved house plans and mixes, so copy those first if you need them.

It planned 3 house pairs with the LLM, all valid on the first try. Its results are in
`PROGRESS_SUMMARY.md`. That file, `BUILD_WALKTHROUGH.md`, `AUDIT.md` and the separate `mixmentor_bot/`
chatbot are from the house phase and **describe house, not the current app**.

## Files

| Where | What |
|---|---|
| `rules_dnb.yaml` | The drum and bass rules and limits |
| `src/djmix/dnb/` | Drum and bass: beat grid, beat 1, drops, baseline, LLM planner, rule check |
| `src/djmix/webapp/`, `webapp/` | The app's server (FastAPI) and page (React) |
| `src/djmix/` | Shared steps (separation, rendering, checks) and the house version |
| `scripts/` | Commands. D&B: `run_app.py`, `mix_two.py`, `make_dnb_mix.py`, `plan_dnb_llm.py`, `render_dnb_naive.py` |
| `data/dnb_tracks.csv` | The list of D&B songs |
| `plans/dnb_rolling/`, `plans/dnb_llm/` | Saved baseline and LLM plans. `FALLBACK` in a name means the LLM run failed |
| `plans/dnb_baseline/` | Plans of the first, hand-written D&B baseline, which was replaced |
| `tests/` | Automatic tests |
| `notes/` | Sources (`REFERENCES.md`) and version problems (`SPIKE_NOTES.md`) |
| `exam/` | Separate exam work for the same course, not part of the app |

Not in git: `data/tracks/`, `data/uploads/`, `data/tracks_wav/`, `data/cache/`, `outputs/` and `.env`.

## Main sources

- Vande Veire, L., & De Bie, T. (2018). From raw audio to a seamless mix: Creating an automated DJ system
  for Drum and Bass. *EURASIP Journal on Audio, Speech, and Music Processing*. https://doi.org/10.1186/s13636-018-0134-8
- Rouard, S., Massa, F., & Défossez, A. (2023). Hybrid Transformers for Music Source Separation (Demucs). ICASSP.
- Foscarin, F., Schlüter, J., & Widmer, G. (2024). Beat This! Accurate Beat Tracking Without DBN Postprocessing. ISMIR.

More sources, and what was read of each, are in [`notes/REFERENCES.md`](notes/REFERENCES.md).

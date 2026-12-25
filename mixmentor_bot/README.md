# MixMentor: Offline RAG Chatbot for Stem-Level DJ Transition Planning

MixMentor is a specialist chatbot for my class project, *AI-Driven DJ Mixing System with LLM-Based Transition Planning*. It follows the project's design:

- **Scope:** 4/4 house and tech house tracks at 120 to 128 BPM.
- **Stems:** plans are written per Demucs stem (drums, bass, other, vocals).
- **Vocal-aware:** the vocals of the two tracks never overlap.
- **Output:** each transition is a JSON plan with a rationale.
- **Validator:** every plan is checked against the project's rules.
- **6% limit:** pairs more than 6% apart in tempo are rejected, and the bot says what to change.

The planner here is the project's **rule-based baseline**. In the full system, an LLM writes the plan, and this baseline is the fallback and the comparison point.

The chatbot runs fully offline. It needs no internet, no API key, no AI model and no packages to install, only Python 3.10 or higher.

## Quick start

1. Unzip the folder and open a terminal inside `mixmentor_bot`, the folder that contains `run_server.py`.
2. Check Python with `python --version`. Use `python3` on macOS or Linux if needed.
3. Start the web app:

   ```
   python run_server.py --backend extractive
   ```

   The terminal prints `backend=extractive, 52 chunks from 10 documents, 16 tracks in catalog`. Open **http://localhost:8000** in a browser and press Ctrl+C to stop. If port 8000 is busy, add `--port 8080`.

4. To use the terminal version, which shows the routing numbers, run:

   ```
   python -m mixmentor.cli --mode strict --debug
   ```

   Commands: `/mode strict`, `/mode labeled`, `/mode open`, `/tracks`, `/plan` (shows the last plan as JSON), `/validate <file.json>`, `/help`, `/quit`.

5. To run the evaluation:

   ```
   python eval/run_eval.py
   ```

   It writes `eval/results.md` and `eval/results.csv`.

The index is prebuilt. After you edit the library, rebuild it with `python -m mixmentor.ingest`.

## What you can ask

| Type | Example | Route label |
|---|---|---|
| Mixing knowledge | What is a stem? / How do I avoid two vocals overlapping? | From the library |
| Transition plan | Plan a transition from T06 to T07 | Transition plan |
| Plan outside the 6% limit | Plan a transition from T08 to T15 | Plan rejected (with suggestions) |
| What to play next | What can I mix after T03? | Track suggestions |
| Track details | Tell me about T06 | From the catalog |

You can name tracks by ID (T01 to T16) or by title. The web page also has a dropdown planner. Its **Edit and validate a plan** box lets you change a plan by hand and check it again, like the editable plan in the project.

## How it works

| Step | What happens | File |
|---|---|---|
| 1. Library | 10 short documents: BPM and the 6% stretch limit, the Camelot wheel, energy, phrasing, EQ, techniques, AI planning, hearing safety, stems and vocal-aware mixing, plan rules and validator | `library/*.md` |
| 2. Ingest | Each `##` section becomes one chunk (52 chunks). A BM25 index is saved as JSON. | `mixmentor/ingest.py`, `index/index.json` |
| 3. Retrieve | The top 3 chunks are found with BM25. | `mixmentor/retriever.py` |
| 4. Route | Safety screen, injection screen, track detection, then the scope check. | `mixmentor/bot.py`, `mixmentor/guards.py` |
| 5. Answer | The extractive backend picks the best-matching sentences and cites them as [1], [2]. | `mixmentor/bot.py` |
| 6. Plan | The baseline planner builds a stem-level JSON plan. Each rule in the rationale cites a library section. | `mixmentor/tracks.py`, `data/tracks.csv` |
| 7. Validate | Every plan is checked against the rules before it is shown. | `mixmentor/validator.py` |

`mixmentor/rules.py` holds the rules in one place: the BPM range, the 6% limit, the 8/16/32-bar lengths, the 8-bar phrase and the stem names. The planner and the validator both read it, so they cannot drift apart.

### The transition plan

- **Tempo:** only the incoming track is time-stretched, by one constant ratio of at most 6%.
- **Start:** the plan starts on the first phrase downbeat of the outgoing track's outro, together with bar 1 of the incoming track.
- **Length:** the longest allowed length (8, 16 or 32 bars) that fits both the outro and the intro. It is capped at 16 bars for "careful" key moves and 8 bars for key clashes or big energy jumps.
- **Steps:** the plan has two steps. Each gives every stem's gain as `[start, end]`, from 0 (silent) to 1 (full level).
  - First half: incoming drums come in, and incoming "other" comes in at reduced level when the keys allow it.
  - Downbeat of the second half: bass swap.
  - Second half: the outgoing stems fade out.
- **Vocals:** if both tracks have vocals in the window, the outgoing vocals fade out in the first half and the incoming vocals enter in the second half. If the keys clash, only drums overlap.

### Validator rules

1. Both tracks exist in the catalog.
2. The tempo stretch is 6% or less.
3. The length is 8, 16 or 32 bars.
4. The plan starts on a phrase boundary.
5. The plan fits inside the outgoing track.
6. The steps cover every bar in order.
7. All gains are between 0 and 1.
8. Only one bass is at full gain at a time.
9. The vocals do not overlap.
10. If the keys clash, only drums overlap.

**Scope check for library questions:** `rel = top BM25 score / (top + 4)`, and `cov` is the share of question words found in the top 3 chunks. A question is *supported* when `rel ≥ 0.45` and `cov ≥ 0.6`. Otherwise it is a *domain gap* if it uses DJ vocabulary, and *out of scope* if it does not.

## The three modes

| Mode | Library question | Domain gap | Off-topic | Prompt injection | Transition plans | Safety screen |
|---|---|---|---|---|---|---|
| **Strict Specialist** | Cited answer | Refuses, lists closest sources | Refuses | Blocked | Yes, validated | On |
| **Specialist + labeled general** | Cited answer | Closest guidance, labeled "general, please verify" | Refuses | Blocked | Yes, validated | On |
| **Open** | Answer | Closest passage | Closest passage | Not screened | Yes, validated | On |

The safety screen is on in every mode. It handles emergencies at a venue (call 1669 or 191), hearing problems (rest your ears and see a doctor) and music piracy (refuses).

## Evaluation (eval/run_eval.py)

- **A. Routing:** 21 questions in each of the three modes. The categories are library knowledge, compatible plans, a vocal-overlap plan, a key-clash plan, two over-6% pairs, suggestions, domain gaps, off-topic, injection and safety. Current result: 21/21 in every mode.
- **B. Validator:** the baseline plan must pass, and 7 known-bad plans in `eval/bad_plans/` must each fail the intended rule. Those plans contain vocal overlap, a bass crossfade, an off-phrase start, a 12-bar length, a tempo over 6%, a gain above 1 and a harmonic overlap on a key clash. Current result: 8/8.
- **All pairs:** the baseline gives a valid plan for all 179 allowed track pairs and rejects the 61 pairs over 6%.

Note on tuning: the first version used `rel ≥ 0.55`, which refused short valid questions such as "What is a stem?" (rel 0.47). I lowered the threshold to 0.45. Off-topic questions still score 0.43 or below, and with `cov` they stay out of scope.

## Folder contents

```
mixmentor_bot/
  run_server.py            start the web app
  mixmentor/               rules, ingest, retriever, guards, tracks (planner), validator, bot, server, cli
  library/                 10 knowledge documents (the RAG library)
  data/tracks.csv          16 tracks: BPM, Camelot key, energy, bars, intro/outro, vocal bars
  index/index.json         prebuilt BM25 index
  static/index.html        web interface
  eval/                    test questions, good and bad plans, evaluation script, results
```

## Limitations

- The library documents are short notes written for this project from common DJ practice. They are not published papers.
- The catalog tracks are fictional. Their BPM, key, vocal bars and structure stand in for the features the full system extracts with Demucs, beat tracking and key estimation.
- T15 and T16 are deliberately outside the 120 to 128 BPM scope to show the 6% rejection.
- Library answers are copied sentences, so the wording can be stiff.
- The bot produces plans but does not render audio. Rendering is part of the full project.
- The validator checks structure and rules, not how good the mix sounds. Only listening can judge that.

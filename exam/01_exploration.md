# 01 — Codebase exploration (CSC493/691 take-home)

Read-only exploration done on 2026-12-15. Only this file was written.

**Important about line numbers.** Many of the files cited here are **uncommitted** (git shows
them as modified or untracked; the last commit is `77f8a96`). All `file:line` references are to
the **working tree as it is today**, not to any commit. If you commit or edit first, re-check them.

`.env` was **not** opened (project rule in `CLAUDE.md`).

---

## 0. Which folders were explored

| Folder | What it is |
|---|---|
| `./` (repo root, package `src/djmix/`) | The class project: **AI-driven DJ mixing system** (prototype v0). |
| `./mixmentor_bot/` | **MixMentor**, an offline RAG chatbot about DJ transition planning. |
| `./midterm_rag` | **Does not exist.** |

**UNSURE:** the task said the midterm RAG chatbot is at `[PATH, or "./midterm_rag"]`, and that path
was never filled in. `./midterm_rag` is not there. `mixmentor_bot/` is the only RAG chatbot in the repo.
Its README calls it "Offline RAG Chatbot for Stem-Level DJ Transition Planning", so I **assume** it is the
midterm chatbot. Confirm this before you cite it as "the midterm".

---

## 1. What the project does, its architecture, and the main files

### 1a. The DJ mixing system (`src/djmix/`, `scripts/`)

**In plain words.** It takes two house/EDM tracks and makes a ~1 minute WAV in which a DJ-style
transition moves from the first track ("outgoing") into the second ("incoming"). It:
1. converts the audio to WAV,
2. splits the transition regions into 4 stems (drums, bass, other, vocals) with Demucs,
3. finds beats and downbeats (Beat This),
4. measures per-bar energy, vocal activity, bass activity, key and 16-bar blocks,
5. writes a **JSON transition plan**, either with a rule-based baseline or with an LLM,
6. **validates** the plan against `rules.yaml`,
7. renders the plan to audio (time-stretch the incoming track, apply per-stem gain envelopes,
   normalise to −1 dBFS) and checks the beat alignment.

v0 runs on 3 pairs: t01→t02, t02→t04, t04→t01 (`src/djmix/config.py:36`).

**Architecture.** A pipeline of stages. Each stage is its own module with JSON (or WAV) in and out,
and heavy results are cached:

```
data/tracks/*.mp3 ──convert_to_wav──► data/tracks_wav/*.wav
        │
        ├─► analyze/beats.get_beats()  ──► cached beats/downbeats
        ├─► separate.get_stems()       ──► data/cache/stems/ (transition regions only)
        └─► scripts/make_features.py   ──► outputs/features/<track>.json
                       (energy, vocal/bass activity, key, 16-bar blocks)
                                   │
            ┌──────────────────────┴───────────────────────┐
  planners/baseline.py (rules)                 planners/llm_planner.py + llm.py (LLM)
            └──────────────► plan JSON ◄──────────────────┘
                                   │
                         validate.py  (rules.yaml)
                                   │
                   render.py ──► outputs/mixes/*.wav + alignment check
```

**Main files**

| File | What it does |
|---|---|
| `rules.yaml` | Single source of truth for transition rules (lengths, bass, vocals, gains, tempo, key, output peak). |
| `src/djmix/config.py` | Paths and constants. It loads `rules.yaml` (`config.py:45-56`) and holds the LLM settings (`config.py:107-118`). |
| `src/djmix/audio_io.py` | Reads and writes WAV files. |
| `src/djmix/analyze/beats.py` | `get_beats()`: Beat This (or the librosa fallback), cached, WAV-only. Also beat QA. |
| `src/djmix/analyze/energy.py` | Per-bar RMS level, and vocal and bass "active" flags from the stems. |
| `src/djmix/analyze/key.py` | Key estimation (chroma + profiles), Camelot codes and `clash_score`. |
| `src/djmix/analyze/structure.py` | Fixed 16-bar blocks (msaf was dropped) and energy/bass boundary detection. |
| `src/djmix/separate.py` | Demucs `htdemucs` separation of the transition regions only, cached. |
| `src/djmix/tempo.py` | Tempo folding into 120–128 BPM, least-squares tempo from downbeats, the 6% gap check and the stretch ratio. |
| `src/djmix/plan.py` | Plan JSON schema, the gain-envelope maths (`gain_at`), the shape check, and the span/region checks. |
| `src/djmix/planners/baseline.py` | Rule-based planner: stable downbeat, LUFS level match, fixed envelopes (bass swap and vocal handover at the midpoint). |
| `src/djmix/llm.py` | One OpenAI Responses API call returning a compact JSON decision (strict JSON schema), with a cost estimate. |
| `src/djmix/planners/llm_planner.py` | Builds the prompt from the features, expands the decision into a full plan, then validates, retries (max 3) or falls back to the baseline. |
| `src/djmix/validate.py` | Checks a plan against `rules.yaml` and returns plain-language errors, which are fed back to the LLM. |
| `src/djmix/render.py` | Renders the plan to WAV (stretch, envelopes, 5 ms ramps, normalise) and measures or predicts drift for the alignment verdict. |
| `src/djmix/clicks.py` | Click-track overlay for checking beats by ear. |
| `scripts/convert_to_wav.py` | ffmpeg conversion to 44.1 kHz stereo WAV. |
| `scripts/separate_all.py` | Runs Demucs for every needed region. |
| `scripts/make_features.py` | Writes `outputs/features/<track>.json`. |
| `scripts/make_plan.py` | Writes baseline plans to `plans/baseline/`. |
| `scripts/plan_llm.py` | Writes LLM plans to `plans/llm/` and logs every call to `outputs/qa/llm_log.csv`. |
| `scripts/render_plan.py` | Renders plans and writes `outputs/qa/alignment.csv`. |
| `scripts/render_naive.py` | Naive full-mix crossfade, kept for comparison. |
| `scripts/beat_qa.py`, `scripts/msaf_qa.py`, `scripts/check_keys.py`, `scripts/check_env.py` | QA and environment checks. |
| `tests/test_*.py` | pytest suite (beats, separate, tempo, plan, baseline, render, analyze, validate, llm). |
| `.claude/skills/transition-rules/SKILL.md` | Claude Code skill stub that explains the rules. It says `rules.yaml` is the source of truth. |

### 1b. MixMentor RAG chatbot (`mixmentor_bot/`)

**In plain words.** An offline chatbot with no LLM, no API key and no third-party packages. It
answers DJ-mixing questions by **retrieving** sections from 10 short markdown documents (BM25) and
**copying the best-matching sentences** with citations. It also plans transitions between 16
fictional catalog tracks using a rule-based planner, and validates every plan before showing it.
It has 3 modes (strict / labeled / open), an always-on safety screen and a prompt-injection screen.

**Architecture:** `library/*.md` → `ingest.py` (one chunk per `##` section, BM25 index in
`index/index.json`) → `retriever.py` (top 3) → `bot.py` (route: safety → injection → track
detection → scope check) → extractive answer **or** `tracks.plan()` → `validator.validate()`.
Interfaces: `server.py` (HTTP on 127.0.0.1) + `static/index.html`, and `cli.py`.

| File | What it does |
|---|---|
| `mixmentor/rules.py` | The rule constants (BPM range, 6%, lengths, 8-bar phrase, stems), shared by the planner and the validator. |
| `mixmentor/text.py` | Tokeniser, stopwords, light stemming, sentence splitter. |
| `mixmentor/ingest.py` | Builds the BM25 index from `library/*.md`. |
| `mixmentor/retriever.py` | BM25 scoring, search (top-k) and query-term coverage. |
| `mixmentor/guards.py` | Regex screens for injection and safety. |
| `mixmentor/tracks.py` | Catalog loading, track finding, key/energy relations, next-track suggestions, rule-based `plan()`. |
| `mixmentor/validator.py` | 10 rule checks on a MixMentor plan. |
| `mixmentor/bot.py` | Routing, the three modes, extractive answers, citation of plan rules. |
| `mixmentor/server.py`, `run_server.py`, `static/index.html` | Local web app. |
| `mixmentor/cli.py` | Terminal chat with `/plan`, `/validate`, `/mode` and other commands. |
| `eval/run_eval.py` + `eval/test_questions.csv`, `eval/bad_plans/*.json` | Routing eval (21 questions × 3 modes) and validator eval (1 good + 7 bad plans). |

Note: the MixMentor plan format (`from`/`to`/`steps`) is **different** from the djmix plan format
(`outgoing`/`incoming`/`gains`), and the two validators are separate code.

---

## 2. Agent ideas in the code

### 2.1 Tools / function calling — **ABSENT** (as real LLM tool calling)

No code passes `tools=` / function definitions to a model, and no model chooses which function to call.
Related code that is **not** tool calling but is worth mentioning:
- `src/djmix/llm.py:180-188`: the single model call uses **structured output**
  (`text.format = json_schema`, `strict: True`) with `DECISION_SCHEMA` (`llm.py:34-68`). The model
  fills in one fixed JSON object. It does not call functions.
- `src/djmix/planners/llm_planner.py:338-345`: after the model answers, **the code (not the model)**
  calls `expand_decision`, `validate` and `available_audio_errors`. The validator acts like a
  tool, but it is called by a fixed control flow.
- `mixmentor_bot/mixmentor/bot.py:193-200`: deterministic **routing** to "tool-like" functions
  (`_plan_answer`, `_suggest`, `_track_info`) based on how many track IDs are in the question. It uses
  if/else, with no LLM.

### 2.2 Memory — **PARTLY PRESENT**

| Kind | Status | Where | What it does |
|---|---|---|---|
| Conversation history | **ABSENT** | — | `MixMentorBot.answer()` (`bot.py:175`) handles each question alone, and the LLM planner sends only system + user messages (`llm.py:182-183`). No chat history is kept. |
| Short-term memory in a retry loop | present | `src/djmix/llm.py:171-177`; `src/djmix/planners/llm_planner.py:314, 359` | On retry, the previous validator errors are added to the prompt ("YOUR PREVIOUS ANSWER WAS REJECTED…"), so the model sees why its last answer failed. Only the errors are kept, not the earlier answer. |
| Session state | present (small) | `mixmentor_bot/mixmentor/cli.py:30, 70-71` (and `cli.py:29, 62-66` for mode) | The CLI remembers `last_plan` (for `/plan` and `/validate` with no file) and the current `mode` during one terminal session. |
| RAG retrieval | present | `mixmentor_bot/mixmentor/ingest.py:17-47`; `mixmentor_bot/mixmentor/retriever.py:8-38`; used in `bot.py:78-90` and `bot.py:98-109` | Markdown sections become chunks with a BM25 inverted index saved to `index/index.json`. `search()` returns the top 3 chunks, and `coverage()` measures how many question words they contain. These feed the scope decision and the citations. |
| Vector store / embeddings | **ABSENT** | — | Retrieval is **sparse BM25 (keyword)**, not dense vectors. Do not call it a vector store. |
| Persistent cache (not agent memory) | present | e.g. `src/djmix/analyze/beats.py:31` (`get_beats`, cached), `src/djmix/separate.py:125`, `191` | Heavy results are cached on disk. This is computation caching, not agent memory. |
| The djmix LLM has no RAG | — | `src/djmix/planners/llm_planner.py:90-150` | The prompt is built from that pair's feature JSON and the rules. Nothing is retrieved from a library. |

### 2.3 Multi-agent delegation — **ABSENT**

There is one LLM call site (`src/djmix/llm.py:180`). No agent hands work to another agent.
The closest pattern is a **generator + deterministic critic** loop (`llm_planner.py:316-362`:
LLM proposes → `validate()` critiques → retry → baseline fallback). The critic is ordinary code,
not an agent, so this is **not** multi-agent.

### 2.4 Evaluation / observability — **PRESENT**

| Where | What it does |
|---|---|
| `src/djmix/llm.py:194-209` | Per-call record: model, reasoning effort, latency, input/output/reasoning tokens, estimated cost. |
| `src/djmix/llm.py:143-153` | Cost estimate from hand-entered prices (`config.py:116-118`). Labelled as an estimate. |
| `src/djmix/planners/llm_planner.py:317-321, 350-358` | One record per attempt, with `validator_errors` and `outcome` (`valid` / `retry` / `failed` / `unavailable` / `api_error: …`). |
| `src/djmix/planners/llm_planner.py:381-389` | A fallback plan records `fallback: true`, `fallback_reason`, `attempted_planner` and `llm_attempts`, so the output itself shows what happened. |
| `scripts/plan_llm.py:26-30, 107-117` | Writes every attempt to `outputs/qa/llm_log.csv` and prints the total estimated cost. The current CSV shows 3 pairs, each `valid` on attempt 1. **UNSURE:** whether those were real API calls cannot be proven from code alone, but the CSV has non-zero tokens and latency. |
| `tests/test_llm.py:3-8, 32-66` | Tests of LLM handling with a **fake client** (no network): parsing, retry, 3-failure fallback, timeout, API error, malformed JSON, kill switch, missing key (tests at `:69-293`). These test the **control logic around** the LLM. They do not test output quality. |
| `tests/test_validate.py:49-291` | Validator tests: deliberately broken plans must be rejected. `:186` checks that a skipped rule is reported as skipped, not passed. `:270` runs the real `plans/baseline/*.json` through `validate()`. |
| `src/djmix/validate.py:26-47` | The validator is itself an automatic check of LLM output (every LLM plan is validated at `llm_planner.py:340`). |
| `src/djmix/render.py:401-483` (verdicts at `:436-466`) | Beat-alignment check after rendering: PASS / WARN / FAIL / CHECK BY EAR, from predicted and measured drift. `scripts/render_plan.py:21, 57, 110-114` writes `outputs/qa/alignment.csv`. |
| `src/djmix/render.py:199-217` | Records the peak before and after normalisation in the render result. |
| `scripts/check_keys.py:1-16` | Measures key-detection accuracy against `data/key_reference.csv`. |
| `scripts/beat_qa.py`, `src/djmix/analyze/beats.py:164-189` | Beat-tracking QA thresholds and the `qa_beats()` check. |
| `mixmentor_bot/eval/run_eval.py:13-65` | Routing eval: expected vs actual `behavior` per question per mode (`:17-25`). Validator eval: each bad plan must fail its `_expect_fail` rule (`:34-40`). Writes `results.md` / `results.csv`. |
| `mixmentor_bot/mixmentor/bot.py:78-90` | Per-answer debug metrics (`rel`, `cov`, `in_domain`, `scope`), shown with `--debug` (`cli.py:18-19`). |
| Logging library / tracing | **ABSENT.** No `logging` / OpenTelemetry traces. Observability is CSV files and printed output. `bot.py:50` stores a `log` flag that is never used. |

### 2.5 MCP — **ABSENT**

No MCP server or client code. A search for "mcp" / "model context protocol" over `*.py, *.md,
*.json, *.yaml, *.txt` (excluding `.venv`, `.git`) found nothing. `.claude/skills/transition-rules/SKILL.md`
is a Claude Code **skill**, not MCP.

### 2.6 Agent security — **PRESENT (several layers)**

| Concern | Where | What it does |
|---|---|---|
| Secrets handling | `src/djmix/llm.py:21-23, 100-106, 131-140` | The key is loaded from `.env` with python-dotenv and passed straight into `OpenAI(api_key=…)`. The docstring says it is never printed or logged. |
| Secrets in logs | `src/djmix/llm.py:200-208`; `scripts/plan_llm.py:6, 28-30` | The log fields contain no key. |
| Secrets in git | `.gitignore:9-10` | `.env` is gitignored. |
| Kill switch | `src/djmix/llm.py:109-122`; `llm_planner.py:294-296` | `LLM_ENABLED=false` or a missing key means no API call is made, and the planner falls back to the baseline. Tested at `tests/test_llm.py:240-270`. |
| Output validation (LLM output is untrusted) | `src/djmix/llm.py:67` (`additionalProperties: False`), `:185-186` (strict schema); `llm_planner.py:165-191` (range checks raise `ValueError`); `:338-348` (`validate` + audio-region check) | The model output must match a strict schema, then pass range checks and the full rule validator before it is used. |
| Constrained action space | `src/djmix/planners/llm_planner.py:55-85, 140-146` | The model is only offered cue indices that the code already found usable. |
| Failure containment | `src/djmix/planners/llm_planner.py:322-336`; `src/djmix/config.py:112-113` | 30 s timeout and max 3 attempts. Any exception falls back to the baseline. |
| Input validation (files) | `src/djmix/analyze/beats.py:73-80` | `require_wav()` refuses non-WAV input. |
| Prompt-injection defence | `mixmentor_bot/mixmentor/guards.py:4-8, 25-26`; used at `bot.py:187-191` | A regex blocks phrases like "ignore previous", "system prompt", "jailbreak" in strict/labeled modes. Open mode turns it off on purpose (`bot.py:188`, `bot.py:10-11`). Regex only, so it is easy to bypass. |
| Safety screen | `mixmentor_bot/mixmentor/guards.py:10-32`; `bot.py:181-185` | Emergency / hearing / piracy messages, on in every mode. |
| Web input validation | `mixmentor_bot/mixmentor/server.py:32-36, 40-45` | Bad JSON gives a 400 or a failed "Plan is readable JSON" check. The mode is forced to a known value at `bot.py:176`. |
| Network exposure | `mixmentor_bot/mixmentor/server.py:57` | Binds to `127.0.0.1` only. |
| Backend lock | `mixmentor_bot/mixmentor/bot.py:45-46` | Only the offline `extractive` backend is allowed. |
| Prompt injection into the **djmix** LLM | **ABSENT** | `llm_planner.py:108` puts `artist` and `title` from `data/tracks.csv` into the prompt without cleaning them. The risk is low because you write that CSV yourself, but there is no defence. |
| Permission checks in code | **ABSENT** | No user, role or permission checks. The rules about which files Claude Code may touch (`data/tracks/` read-only, never open `.env`) are in `CLAUDE.md` "Safety", which is process guidance, not code. |

---

## 3. Where the core rules and logic live

| Rule / logic | Location |
|---|---|
| **All rule values** (single source of truth) | `rules.yaml:12-81`: downbeat start `:17-21`, lengths `:25-26`, one full-gain bass `:31-33`, no vocal overlap `:36-38`, gain range `:42-43`, 6% tempo gap `:48`, 120–128 BPM band `:51-52` + tolerance `:69`, key clash (not enforced) `:76-77`, output peak `:81` |
| Rules loaded into constants | `src/djmix/config.py:45-67, 127` |
| **Plan validation (the referee)** | `src/djmix/validate.py:26-47` (entry point). Length `:50-59`, gain range `:62-78`, bass `:89-106`, vocals `:109-155`, tempo gap + BPM band + stretch ratio `:158-205`, cue on downbeat `:208-237`, key clash `:240-257` |
| Plan shape check | `src/djmix/plan.py:262-333` |
| Gain envelope meaning (instant step = repeated bar) | `src/djmix/plan.py:42-55` (doc), `gain_at` at `:71` |
| Tempo folding / gap / stretch ratio | `src/djmix/tempo.py:18` (`fold_tempo`), `:112-118` (`tempo_gap_pct`), `:121-130` (`stretch_ratio`), `:133-165` (`tempo_gap_check`) |
| Key compatibility (Camelot clash score) | `src/djmix/analyze/key.py:62-92` |
| Baseline planner logic | `src/djmix/planners/baseline.py:131-156` (envelopes), `:161` (`make_baseline_plan`), `:54` (stable downbeat), `:92-128` (LUFS level match) |
| LLM decision → plan | `src/djmix/planners/llm_planner.py:28-50` (envelopes), `:155-279` (`expand_decision`), retry loop `:284-362` |
| Output peak −1 dBFS | `src/djmix/render.py:198-205` |
| Beat-alignment scoring | `src/djmix/render.py:401-483`, thresholds `src/djmix/config.py:95-99` |
| **MixMentor rules** | `mixmentor_bot/mixmentor/rules.py:3-8` |
| MixMentor validator (10 checks) | `mixmentor_bot/mixmentor/validator.py:13-69` |
| MixMentor planner / key and energy relations | `mixmentor_bot/mixmentor/tracks.py:60-69` (`key_relation`), `:71-75` (energy), `:83-93` (`suggest_next`), `:99-177` (`plan`) |
| MixMentor routing / scope thresholds | `mixmentor_bot/mixmentor/bot.py:21-22` (thresholds), `:78-90` (`_metrics`), `:175-229` (`answer`) |

---

## 4. Three candidate small agents

Criteria: **(a)** does a real job, **(b)** has a deterministic ground truth for marking an eval set,
**(c)** needs only read-only tools. Scores: ✔ strong, ~ partial.

| Rank | Agent | (a) real job | (b) deterministic ground truth | (c) read-only |
|---|---|---|---|---|
| 1 | **Plan Referee** | ✔ | ✔ | ✔ |
| 2 | **Next-Track Scout** | ✔ | ✔ | ✔ |
| 3 | **Rationale Fact-Checker** | ✔ | ~ (numbers yes, musical claims no) | ✔ |

### Rank 1 — Plan Referee
**Job:** given a plan JSON (baseline, LLM or hand-edited), say whether it is legal, which rules
fail, where (bar / time), and what minimal change would fix it, citing `rules.yaml`. This is what a
person needs after editing a plan, and what the LLM planner needs on a retry.
**Ground truth:** `djmix.validate.validate()` (`src/djmix/validate.py:26`) gives a deterministic
pass/fail list per plan. For an eval set, reuse the broken-plan builders in
`tests/test_validate.py:60-156`, plus `mixmentor_bot/eval/bad_plans/*.json`, which each carry an
`_expect_fail` label (checked in `run_eval.py:38`). Mark: verdict correct, failing rule(s) correct,
and the bar number correct.
**Tools (all read-only):**
- `read_plan(path)`: load a plan JSON (`djmix.plan.load_plan`, `plan.py:360`)
- `read_rules()`: return the `rules` dict (`config.load_rules`, `config.py:45`)
- `run_validator(plan)`: call `validate()`, which is a pure function with no writes
- `get_downbeats(track_id)`: cached downbeats (`get_beats`, which only reads once the cache exists; **UNSURE:** on a cache miss it computes and writes a cache file, so the tool should refuse a miss)
- `gain_at(plan, role, stem, bar)`: inspect an envelope (`plan.py:71`)

### Rank 2 — Next-Track Scout
**Job:** given the track now playing, list which catalog tracks can legally follow, ranked, with
the reason (tempo gap %, stretch ratio, Camelot relation). This is a real DJ set-planning job and
the "what can I mix after T03?" route in MixMentor.
**Ground truth:** fully deterministic. Tempo uses `tempo_gap_check` (`tempo.py:133`) and key uses
`clash_score` (`key.py:62`). For MixMentor, `suggest_next` (`tracks.py:83-93`) and the README's
179 allowed / 61 rejected pairs over the 16-track catalog give a ready labelled set (allowed vs
rejected for every pair). **UNSURE:** I did not re-run the 179/61 count. It comes from the README.
**Tools (all read-only):**
- `list_tracks()`: read `data/tracks.csv` or `mixmentor_bot/data/tracks.csv`
- `get_track_features(track_id)`: read `outputs/features/<id>.json` (bpm, key)
- `tempo_gap(a, b)`: `tempo_gap_check`, pure
- `key_clash(a, b)`: `clash_score`, pure
- (optional) `search_library(query)`: MixMentor `Retriever.search` to cite the 6% / Camelot sections

### Rank 3 — Rationale Fact-Checker (a "commentator" that is kept honest)
**Job:** check that the LLM's free-text `rationale` in `plans/llm/*.json` agrees with the plan it
came with and with the features, for example "bass swap at bar 8" against
`llm_decision.bass_swap_bar`, or "incoming bass starts at bar 4" against the `bass_active`
flags. Then flag unsupported claims. This catches a known LLM failure: the reasoning text and
the decision disagree.
**Ground truth:** partly deterministic. Numeric and factual claims (bar numbers, length,
which stem is active in a bar, tempo values) can be checked exactly against the plan JSON and
`outputs/features/*.json`. Musical-quality claims ("energy stays high", "sounds smooth") have
no deterministic answer and would need listening, so they should be marked "not checkable".
That is why this one ranks third on (b).
**Tools (all read-only):**
- `read_plan(path)`
- `get_bar_features(track_id, bar)`: energy_dbfs, vocal_active, bass_active from the features JSON
- `read_alignment_csv()`: `outputs/qa/alignment.csv` / `alignment_llm.csv` verdicts
- `read_llm_log()`: `outputs/qa/llm_log.csv` (attempts, outcomes)

**Why not a play-tester or a renderer agent:** rendering writes WAV files and needs Demucs and
Beat This caches, so it fails (c). Judging how good a mix sounds has no deterministic ground
truth, so it fails (b).

---

## UNSURE list (summary)
1. The midterm path was not given. I assumed `mixmentor_bot/` is the midterm RAG chatbot.
2. Whether `outputs/qa/llm_log.csv` came from real API calls (it looks like it, but this is not proven from code).
3. The "179 allowed / 61 rejected pairs" figure is from `mixmentor_bot/README.md`. I did not re-run it.
4. Whether `get_beats()` can be read-only: it writes a cache file on a miss.
5. All line numbers are for the uncommitted working tree as of 2026-12-15.

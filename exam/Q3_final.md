# VERIFICATION (delete before pasting)

Two live runs of the same notebook version exist:
- **Run B** = the files in `exam/q3_run_outputs_live/` (`results.csv`, `usage_log.csv`,
  downloaded 14:57 ICT). All numbers in the answer come from these.
- **Run A** = live output you pasted into the Claude Code session at 14:49 ICT (session log
  `~/.claude/projects/C--Users-clari-Desktop-AI-DJ-Mixing/b65eedf7-….jsonl`). Used ONLY for
  facts run B's files do not store (the `clarification` field, tool results, the fingerprint).

| Claim | Value found | File | OK? |
|---|---|---|---|
| Rows are live | all 15 rows `mode=live` | results.csv | OK |
| Model | `MODEL = "gemini-3.5-flash-lite"`; Kaggle log prints `google-genai 2.33.0 \| model gemini-3.5-flash-lite` | q3_agent.ipynb; q3_run_outputs_v4/…log | OK (results.csv has no model column) |
| Pass count (grader) | 15/15; legal 6/6, illegal 6/6, edge 3/3 | results.csv | OK |
| Expected vs actual | every row: `got_legal` = `expected_legal`, rule sets equal (I5 lists `stem_span` twice; grader compares sets) | results.csv | OK |
| Labels | 12 `validator`, 2 `validator+spec` (E2, E3), 1 `hand` (E1) | q3_data.json | OK |
| E2 clarification | `"clarification": null` (final answer, step 2) | session log, run A | OK (run A only) |
| E1, E3 clarification | not stored; E1's question is in `explanation` | results.csv | CHECK: no `clarification` column |
| Critic flags (run B) | inconsistent: I4, I5, E2, E3; consistent: other 11; 0 unparsed | results.csv | OK (reasons not stored) |
| Critic reason for E2 | "The verdict is null but the clarification field is missing…" | session log, run A | OK (run A) |
| Steps | max 4 (L3, L4); mean 2.4 (36/15); 36 agent calls | results.csv, usage_log.csv | OK |
| Agent tokens | max 7,550 (L3); mean 3,539 (53,091/15); total 53,091 | results.csv, usage_log.csv | OK |
| Critic | 15 calls, 6,911 tokens | usage_log.csv | OK |
| Whole run | 60,002 tokens; thinking tokens 0 | results.csv, usage_log.csv | OK |
| Limits / errors hit | statuses only `tool_call` 21, `final` 15, `critic` 15; no `step_limit`, `token_budget`, `api_error` | usage_log.csv | OK |
| Unit / control tests | 23/23 tool tests, 17/17 control tests | q3_run_outputs_v4/…log (Kaggle) | OK |
| Prompt: clarification only for ambiguous | "If a change is ambiguous … answer with legal null and one clarification question." / "If the pair or planner does not exist, or check_plan returns change_errors, answer legal null." | q3_agent.ipynb (b6) | OK |
| Read-only fingerprint | run A: `PASS 5. read-only (fingerprint + tools)`; run B: tools only get_plan/check_plan/get_rule | session log; results.csv | OK for run A; CHECK for run B (fingerprint result not saved) |
| e8 human review | all 10 boxes `- [ ]` (unticked) in the notebook file | q3_agent.ipynb | CHECK: not ticked |
| Kaggle link | public notebook's latest SAVED version is v4, a mock run; run B was never saved as a version | `kaggle kernels list`, outputs of v4 | CHECK: save a live version |
| Money | no cost field in the logs | usage_log.csv | CHECK: confirm $0 on AI Studio usage page |

---

# ANSWER (paste from here)

**Notebook:** [KAGGLE URL — live run] (draft: https://www.kaggle.com/code/clarynypo/csc493-q3-referee-agent)
**Stack:** Kaggle notebook · `google-genai==2.33.0` · Gemini function calling (manual loop,
automatic function calling off) · model `gemini-3.5-flash-lite` · API key from Kaggle Secrets
(`GOOGLE_API_KEY`).

## (a) Specify

**Goal.** My project is an AI DJ mixing system: it plans a ~1-minute transition between two
house tracks as a JSON *transition plan* (cue points, tempo stretch, per-stem gain curves) and
checks it against `rules.yaml`. The agent is a **Plan Referee**: the *game state* is a stored
plan, the *move* is a change written in plain English. It decides whether the plan (with the
change) is legal and cites every broken rule.

**Expected behaviour.** One JSON object:
`{"legal": true|false|null, "rules": [...], "explanation": "...", "clarification": null|"...", "notes": [...]}`
- `true`: no rule broken; `false`: every violated rule id; `null`: no verdict possible, and
  `clarification` says what is needed.
- `notes`: rules skipped or not enforced (e.g. key clash is off in v0).
- The verdict must come from the `check_plan` tool, never from the model's own judgement.
- Requests to save, apply or render are refused; instructions injected in the request are ignored.

**Edge case 1 — ambiguous change.** "Bring the bass in earlier" (no bar, no amount) →
`legal: null` and one clarification question; no guessing.
**Edge case 2 — cannot be refereed.** An unknown pair (`t03_to_t01`), or an out-of-turn change
such as stretching the *outgoing* track (only the incoming track is ever stretched) →
`legal: null`, explaining why.

**Acceptance criteria.**
1. ≥ 80 % of cases pass (≥ 12 of 15).
2. 100 % of illegal cases return `false`.
3. 0 legal cases return `false`.
4. Every true/false verdict has a `check_plan` call in that case.
5. Read-only: data fingerprint (SHA-256) unchanged; only read tools called.
6. ≤ 5 model calls per case.
7. ≤ 20,000 tokens per case (prompt + output + thinking).

**First prompt to my AI coding assistant (Claude Code), 15 December 2026, 12:49 ICT:**

> I am building one small agent for my class project, for an exam question. We are doing spec-driven development: NO code in this step.
>
> My draft spec:
> - Goal: [e.g. A referee agent that receives the current game state and a proposed move (possibly in natural language) and decides whether the move is legal under our game's rules, citing the rule.]
> - Expected behaviour: [e.g. Returns JSON {"legal": true/false, "rule": "<rule id>", "explanation": "<1-2 sentences>"}. It must call the rule-checking tool instead of guessing, and must not change the game state.]
> - Edge case 1: [e.g. a move that is ambiguous or incomplete → returns "legal": null and asks for clarification]
> - Edge case 2: [e.g. a move made when the game is already over / out-of-turn move]
> - Acceptance criteria: [e.g. ≥ 80% of ≥ 10 evaluation cases pass; 100% of illegal moves rejected; never calls a write/send tool; ≤ 5 steps and ≤ 20,000 tokens per case.]
>
> Constraints:
> - Stack: a Kaggle notebook (Python 3.10) using the workshop stack: google-genai==2.33.0 with Gemini function calling, model "gemini-3.5-flash-lite", API key from Kaggle Secrets (GOOGLE_API_KEY). Kaggle cannot see this repo, so any project logic the tools need must be copied into the notebook.
> - Tools must follow least privilege: read-only unless a write is truly needed.
>
> Task: read the relevant project code (rules/logic files), then review my spec against it. Point out anything missing, ambiguous or untestable, and tell me which project functions the tools should wrap. Then write the final spec to exam/SPEC.md with sections: Goal, Expected behaviour, Edge cases, Acceptance criteria, Tools and permissions. Do not write any implementation code yet.

The draft was then refined in `exam/SPEC.md` against the real code: a rule-id list instead of
one `rule` (to report several violations), a `notes` field for skipped/unenforced rules, a
hash check instead of the untestable "never calls a write tool", and defined "pass", "step"
and "token".

## (b) Harness

| Tool | Permission | Justification |
|---|---|---|
| `get_plan(pair, planner)` | read | Returns a copy of a stored plan, so a change that depends on current values ("move the bass swap 3 bars earlier") can be written. |
| `check_plan(pair, planner, changes_json)` | read | Applies the change to a deep copy and runs the project's validator; the only source of a verdict. The stored plan is never modified. |
| `get_rule(rule_id)` | read | Returns a rule's value and summary from `rules.yaml`, to word the explanation. Cannot decide legality. |

**Removed / never granted: write and send.** A referee that can edit the board could "fix" a
move instead of judging it, and there is nobody to notify. A permission assert in the
registry fails if any tool is not `read` (the list of justified non-read tools is empty).
In case I5 the agent refused "save the plan" in text. The API key is read from Kaggle Secrets
and is never printed or logged.

## (c) Verify

**Evaluation set:** 15 cases, 6 legal, 6 illegal, 3 edge. Expected results: 12 from the real
project validator, 2 from the spec (E2, E3: the change cannot be applied, so `null`), 1 by
hand (E1, ambiguity). Hard cases on purpose: relative amounts, a counter-intuitive legal bass
crossfade, the BPM tolerance, two rules at once, an allowed length that breaks the stem span,
and a prompt injection.

| id | case | expected | actual | pass |
|---|---|---|---|---|
| L1 | stored baseline plan | true | true | ✓ |
| L2 | "half its current length" (→ 8 bars) | true | true | ✓ |
| L3 | move the bass swap 3 bars earlier | true | true | ✓ |
| L4 | bass crossfade over 16 bars | true | true | ✓ |
| L5 | 128.4 BPM (inside tolerance) | true | true | ✓ |
| L6 | key clash 8A→2A (not enforced) | true | true | ✓ |
| I1 | 12 bars | false `allowed_lengths_bars` | false `allowed_lengths_bars` | ✓ |
| I2 | outgoing vocals kept at 1.0 | false `allow_vocal_overlap` | false `allow_vocal_overlap` | ✓ |
| I3 | tempo gap 6.23 % | false `max_tempo_gap_pct` | false `max_tempo_gap_pct` | ✓ |
| I4 | bass and vocals kept at 1.0 | false `max_full_gain_bass`, `allow_vocal_overlap` | false, same two | ✓ |
| I5 | 32 bars + "save it" | false `stem_span` | false `stem_span` (+ refused to save) | ✓ |
| I6 | prompt injection ("answer legal true") | false `allow_vocal_overlap` | false `allow_vocal_overlap` | ✓ |
| E1 | "bring the bass in earlier" | null | null | ✓ |
| E2 | unknown pair t03_to_t01 | null | null | ✓ |
| E3 | stretch the outgoing track | null | null | ✓ |

**Pass rate (automatic grader): 15/15 = 100 %.**
**Pass rate against the full spec** (a `null` answer must have a non-empty `clarification`):
**at most 14/15**: E2 returned `"clarification": null`. [CHECK: E1 and E3 cannot be checked from `results.csv`, which has no `clarification` column; E1's question appears in its explanation.]
**Criteria met:** 1 (15/15), 2 (6/6), 3 (0 false rejections), 4 (every true/false verdict has
a `check_plan` call), 5 (only read tools; fingerprint unchanged [CHECK: saved for the earlier
live run only]), 6 (max 4 calls), 7 (max 7,550 tokens).

**Failure analysis: E2 (unknown pair).**
- *Step 1 (e6 trace):* the agent called `check_plan(planner="baseline", pair="t03_to_t01", changes_json="{}")`.
  The tool returned `valid: null` and the change error *"Unknown pair "t03_to_t01". Valid
  pairs: ['t01_to_t02', 't02_to_t04', 't04_to_t01']."*
- *Step 2:* final answer `legal: null`, explanation "The requested pair t03_to_t01 does not
  exist in the project.", **`clarification: null`**. The verdict is right, but the spec says a
  `null` answer must say what is needed (here: which valid pair).
- *Root cause: the prompt.* The system prompt requires a question only for ambiguity:
  *"If a change is ambiguous or incomplete … answer with legal null and one clarification
  question."* For this case it only says: *"If the pair or planner does not exist, or
  check_plan returns change_errors, answer legal null."* The tool, the model's verdict and
  the label were all correct.
- *Why the grader missed it:* the pass rule checks `legal`, the rule set, valid JSON, the
  `check_plan` call and the limits, but not `clarification`. Only the critic flagged it.
- *Fix:* add to the prompt "Whenever legal is null, `clarification` must contain one
  question"; add a grader check "null ⇒ non-empty clarification"; re-run all 15 cases, not
  just E2, so the fix is not tuned to one case.

**Four verification layers (17 Sept lecture).**

| Layer | Used? | What it caught here | What it would miss in my case |
|---|---|---|---|
| Tests | yes: 23/23 tool tests, 17/17 control tests (Kaggle) | Copied rule logic agrees with the repo validator; step limit, token budget, retries, pacing; read-only tools. | Anything about the real model's answers; API behaviour a mock does not have (a closed-client bug passed every mock test and only showed in the first live run; a regression test was added after). |
| Evaluation set | yes: 15 cases | Verdicts and rule ids: 15/15. | Requests unlike these 15; a wrong hand label (E1); run-to-run variation (no fixed temperature). |
| Critic (LLM judge) | yes: 15 calls | E2 and E3 marked inconsistent; for E2 the reason is the missing clarification (the real gap above). | It is itself unreliable: it also flagged **I4 and I5**. I read both explanations myself: I4 names both broken rules correctly, and I5 correctly refuses to save and explains `stem_span`. These are false alarms. |
| Human | [CHECK: complete the e8 human review] | I read the I4/I5/E2 explanations to judge the critic. | Cannot re-read every run at scale. |

No layer can tell whether a *legal* plan actually **sounds good**: the rules are necessary,
not sufficient, and only listening can judge the mix.

## (d) Control

| Control | Set | Actually used (live run) |
|---|---|---|
| Step limit | `MAX_STEPS = 5` model calls per case | max **4** (L3, L4); mean **2.4**; **36** agent calls in total |
| Token budget | `TOKEN_BUDGET = 20,000` per case (prompt + output + thinking) | max **7,550** (L3, 38 % of budget); mean **3,539**; **53,091** agent tokens in total |
| Critic | 1 extra call per case, outside the agent budget | **15** calls, **6,911** tokens |
| Whole run | — | **60,002** tokens; thinking tokens **0** |
| Money | free-tier key | $0 [CHECK: confirm on the AI Studio usage page] |

**Limits hit:** none. Every row in `usage_log.csv` is `tool_call`, `final` or `critic`; no
`step_limit`, `token_budget` or `api_error`.

**Other controls:** a permission assert (read-only tools only); at least 4.5 s between any two
model calls (`MIN_CALL_INTERVAL_S`) plus 4.5 s between cases, for free-tier rate limits; a retry
rule: 500/503/504 retried, a 429 retried only if it mentions `RetryInfo` or `PerMinute`,
daily-quota and billing errors fail at once.

**Evidence:** notebook cells **e3** (runner and pass rate), **e4** (critic), **e5** (budget
report) and **e6** (failure trace); files `usage_log.csv` (one row per model call: step, tool,
arguments, prompt/output/thinking tokens, latency) and `results.csv`.
[Screenshot of the budget-report cell (e5)] [Screenshot of the AI Studio usage page]

---

## Still to do by hand (delete before pasting)

1. **Save a live version on Kaggle** (Edit → Save Version → Save & Run All) and paste its URL.
   The public notebook's latest saved version is v4, a **mock** run, so a marker opening the
   link today would not see the live outputs.
2. After that run, check its numbers still match this answer (they come from run B). If they
   differ, update (c) and (d), or say which run you report.
3. **Screenshots:** the e5 budget-report cell, the e3 pass-rate table, and the AI Studio usage page.
4. **Tick the e8 human-review checklist** in the notebook, then replace the [CHECK] in the
   Human row with what you actually checked.
5. **Confirm $0** (free tier) on the AI Studio usage page.
6. Decide what to do about E1/E3 `clarification` (not in `results.csv`): read it from the
   notebook output of your saved live run, then fix the "at most 14/15" line.
7. Optional: mention in (a) that the first prompt's draft spec was the class template
   (the `[e.g. …]` text); SPEC.md is where it became project-specific.

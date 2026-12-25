"""The D&B LLM planner. Same design as the house one: the model makes a small decision,
ordinary code expands it into a plan, the validator checks it, and errors go back.

The model chooses four things, each with one short reason: the outgoing cue, the incoming
cue, the length and the bass switch. The drum, vocal and melody fades follow a fixed recipe
with the same shape as the baseline's, so a comparison shows the effect of those choices.

The model is NEVER shown the baseline plan, told that one exists, or given its reasoning.
The baseline is built only after every attempt has failed.
"""
import json
import math
import time

from djmix import config
from djmix.dnb.planner import build_plan, make_dnb_plan
from djmix.dnb.profile import PROFILE, RULES
from djmix.dnb.validate_dnb import solid, validate_dnb
from djmix.llm import (LLMUnavailable, _client, _extract_text, estimate_cost_usd,
                       llm_enabled, model_name)
from djmix.plan import check_spans_against_stems, stem_regions_from_cache

PLANNER_NAME = "dnb_llm"
REASONS = ("outgoing_cue_reason", "incoming_cue_reason", "length_reason",
           "bass_switch_reason")

SYSTEM_PROMPT = """You are planning one DJ transition between two drum and bass tracks at \
about 174 BPM.

For each track you get its sections, drops, outro, and the bars where its bassline, drums \
and vocals play. Bars are numbered continuously from 0 over the WHOLE track, and every \
number you see for a track uses that numbering. You also get the rules and the cue bars \
you may choose from.

How the mix works:
- The transition starts at outgoing_cue_bar in the outgoing track and, at the same moment, \
at incoming_cue_bar in the incoming track. It lasts length_bars. Then only the incoming \
track plays.
- So the incoming track's own bar X is heard at transition bar X minus incoming_cue_bar.
- The bassline switches instantly from outgoing to incoming at bass_switch_bar, counted \
from the start of the transition. Only one bassline is ever heard.
- Fades of drums, vocals and melody are done for you.

Think about: whether each track is at a musically sensible point when the transition starts \
and when it ends, where the incoming track's drop falls, how the energy moves, and which \
track actually has a bassline playing on each side of the switch. Check that with the bar \
numbers before you answer.

Choose the two cues, the length and the bass switch. Give ONE short sentence of reason for \
each, naming the bars. Return only the decision."""


# ---------------------------------------------------------------- what the model sees

def ranges(flags):
    """[False, True, True, False, True] -> [[1, 2], [4, 4]] (first and last bar)."""
    found = []
    for bar, on in enumerate(flags):
        if on and found and found[-1][1] == bar - 1:
            found[-1][1] = bar
        elif on:
            found.append([bar, bar])
    return found


def usable_cues(analysis, role):
    """Every phrase line of the whole track that works as a cue, for at least one length.

    Returns [{"bar", "time_s", "lengths"}]. Nothing is cut from the list. A line is left out
    only when the track has too few bars before or after it for the excerpt.
    """
    phrase = PROFILE["style"]["phrase_bars"]
    lead_in = PROFILE["excerpt"]["lead_in_bars"]
    lead_out = PROFILE["excerpt"]["lead_out_bars"]
    n_bars = len(analysis["downbeats"]) - 1
    cues = []
    for bar in range(analysis["phrase_origin_bar"], n_bars, phrase):
        if role == "outgoing":
            lengths = [n for n in RULES["allowed_lengths_bars"]
                       if bar >= lead_in and bar + n <= n_bars]
        else:
            lengths = [n for n in RULES["allowed_lengths_bars"]
                       if bar + n + lead_out <= n_bars]
        if lengths:
            cues.append({"bar": bar, "time_s": round(analysis["downbeats"][bar], 1),
                         "lengths": lengths})
    return cues


def summarise(analysis, title):
    """One track for the prompt, with every bar number counted over the whole track."""
    phrase = PROFILE["style"]["phrase_bars"]
    bass = solid(analysis["bass_active"], PROFILE["low_end"]["min_bassline_run_bars"])
    drums, n_bars = analysis["drums_active"], len(analysis["bass_active"])
    levels = analysis["levels_dbfs"]
    total = [sum(10 ** (levels[s][b] / 10) for s in levels) for b in range(n_bars)]

    def loudness(first, last):
        part = total[first:last]
        return round(10 * math.log10(sum(part) / len(part) + 1e-9), 1)

    full = [b for b in range(n_bars) if bass[b] and drums[b]]
    outro = full[-1] + 1 if full else n_bars
    sections = []
    for number, first in enumerate(range(analysis["phrase_origin_bar"], n_bars, phrase)):
        last = min(first + phrase, n_bars)
        sections.append({
            "section": number, "bars": [first, last - 1],
            "time_s": round(analysis["downbeats"][first], 1),
            "starts_with_drop": first in analysis["drops_bar"],
            "loudness_db_each_4_bars": [loudness(b, min(b + 4, last))
                                        for b in range(first, last, 4)],
        })
    return {
        "track_id": analysis["track_id"], "title": title,
        "bpm": round(analysis["bpm"], 2), "total_bars": n_bars,
        "drops_at_bars": analysis["drops_bar"],
        "outro_after_last_full_section": [outro, n_bars - 1] if outro < n_bars else None,
        "sections": sections,
        "bassline_plays_in_bars": ranges(bass),
        "full_drums_play_in_bars": ranges(drums),
        "vocals_play_in_bars": ranges(analysis["vocal_active"]),
    }


def build_prompt(outgoing, incoming, tracks):
    """The user message: both tracks, the rules and the allowed cues."""
    low_end, style = PROFILE["low_end"], PROFILE["style"]
    rules = [
        f"length_bars is one of {RULES['allowed_lengths_bars']}, and the cue you pick must "
        f"list that length.",
        f"bass_switch_bar is a multiple of {style['bass_swap_multiple_bars']}, from "
        f"{style['bass_swap_multiple_bars']} up to length_bars.",
        "No double drop: if the incoming track drops during the transition, the bass must "
        "already have switched, or switch exactly on that drop.",
        f"A thin build-up is allowed: up to {low_end['max_buildup_bars']} bars without any "
        f"bassline, if the incoming track's drop comes right after them.",
        f"Any other stretch without a bassline may last at most "
        f"{low_end['max_accidental_gap_bars']} bars. This includes a stretch that starts in "
        f"the transition and continues after it ends.",
    ]
    one_line = lambda value: json.dumps(value, separators=(",", ":"))

    def track_text(analysis):
        summary = summarise(analysis, tracks[analysis["track_id"]]["title"])
        sections = summary.pop("sections")
        lines = [f"{key}: {one_line(value)}" for key, value in summary.items()]
        return "\n".join(lines + ["sections:"] + ["  " + one_line(s) for s in sections])

    def cue_text(analysis, role):
        return "\n".join("  " + one_line(c) for c in usable_cues(analysis, role))

    return (f"OUTGOING TRACK (you mix OUT of this one)\n{track_text(outgoing)}\n\n"
            f"INCOMING TRACK (you mix INTO this one)\n{track_text(incoming)}\n\n"
            "Ranges are [first bar, last bar], both included.\n\n"
            "RULES\n" + "\n".join(f"- {r}" for r in rules) + "\n\n"
            f"ALLOWED outgoing_cue_bar (whole track)\n{cue_text(outgoing, 'outgoing')}\n\n"
            f"ALLOWED incoming_cue_bar (whole track)\n{cue_text(incoming, 'incoming')}\n")


def decision_schema(outgoing, incoming):
    """The exact answer format. The API itself refuses values outside these lists."""
    step = PROFILE["style"]["bass_swap_multiple_bars"]
    lengths = list(RULES["allowed_lengths_bars"])
    numbers = {
        "outgoing_cue_bar": [c["bar"] for c in usable_cues(outgoing, "outgoing")],
        "incoming_cue_bar": [c["bar"] for c in usable_cues(incoming, "incoming")],
        "length_bars": lengths,
        "bass_switch_bar": list(range(step, max(lengths) + 1, step)),
    }
    properties = {}
    for (name, allowed), reason in zip(numbers.items(), REASONS):
        properties[name] = {"type": "integer", "enum": allowed}
        properties[reason] = {"type": "string",
                              "description": f"One short sentence: why this {name}."}
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


# ---------------------------------------------------------------- decision -> plan

def llm_envelopes(length, switch):
    """Gain envelopes around the model's bass switch.

    The same recipe as the baseline's: the outgoing melody layer is gone by the switch, and
    vocals hand over halfway. With length 32 and switch 24 the two are identical.
    """
    half = length // 2
    fade = min(half, switch - 8)  # the melody layers cross between here and the switch

    def tidy(points):
        """Drop exact repeats, which mean nothing and could look like a step."""
        return [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]

    incoming_other = [[0, 0.0], [fade, 0.7], [switch, 1.0], [length, 1.0]]
    if fade == 0:
        incoming_other = [[0, 0.0], [switch, 1.0], [length, 1.0]]
    return {
        "outgoing": {
            "drums": [[0, 1.0], [half, 1.0], [length, 0.0]],
            "bass": tidy([[0, 1.0], [switch, 1.0], [switch, 0.0], [length, 0.0]]),
            "other": tidy([[0, 1.0], [fade, 1.0], [switch, 0.0], [length, 0.0]]),
            "vocals": [[0, 1.0], [half - 2, 1.0], [half, 0.0], [length, 0.0]],
        },
        "incoming": {
            "drums": [[0, 0.0], [half, 1.0], [length, 1.0]],
            "bass": tidy([[0, 0.0], [switch, 0.0], [switch, 1.0], [length, 1.0]]),
            "other": tidy(incoming_other),
            "vocals": [[0, 0.0], [half, 0.0], [half + 1, 1.0], [length, 1.0]],
        },
    }


def expand_decision(decision, outgoing, incoming, tracks):
    """Turn a decision into a full plan. Raises ValueError with messages for the retry."""
    problems = []
    numbers = {}
    for name in ("outgoing_cue_bar", "incoming_cue_bar", "length_bars", "bass_switch_bar"):
        value = decision.get(name)
        if not isinstance(value, int) or isinstance(value, bool):
            problems.append(f"{name} must be a whole number, got {value!r}.")
        numbers[name] = value
    for name in REASONS:
        if not str(decision.get(name) or "").strip():
            problems.append(f"{name} is empty: give one short sentence.")
    if problems:
        raise ValueError(" ".join(problems))

    length, switch = numbers["length_bars"], numbers["bass_switch_bar"]
    step = PROFILE["style"]["bass_swap_multiple_bars"]
    if length not in RULES["allowed_lengths_bars"]:
        problems.append(f"length_bars {length} is not one of {RULES['allowed_lengths_bars']}.")
    elif not step <= switch <= length or switch % step:
        problems.append(f"bass_switch_bar {switch} must be a multiple of {step} from {step} "
                        f"to {length}.")
    for role, analysis in (("outgoing", outgoing), ("incoming", incoming)):
        bar = numbers[f"{role}_cue_bar"]
        fits = [c["bar"] for c in usable_cues(analysis, role) if length in c["lengths"]]
        if bar not in fits:
            problems.append(f"{role}_cue_bar {bar} cannot be used with length {length}; "
                            f"choose from {fits}.")
    if problems:
        raise ValueError(" ".join(problems))

    reasons = {name: str(decision[name]).strip() for name in REASONS}
    plan = build_plan(outgoing, incoming, tracks, numbers["outgoing_cue_bar"],
                      numbers["incoming_cue_bar"], length, switch,
                      llm_envelopes(length, switch), PLANNER_NAME,
                      " ".join(reasons.values()))
    plan["llm_decision"] = {**numbers, **reasons}
    return plan


# ---------------------------------------------------------------- one call

def ask(prompt, schema, previous=None, client=None):
    """Make ONE call. Returns (answer text, usage record). previous: (answer, errors)."""
    settings = PROFILE["llm"]
    if client is None:
        # The SDK repeats failed calls by itself. That is switched off, so the number of
        # calls that can be billed is exactly the number of attempts in the log.
        client = _client().with_options(max_retries=0)
    content = prompt
    if previous:
        answer, errors = previous
        content += ("\n\nYOUR PREVIOUS ANSWER WAS REJECTED:\n" + answer +
                    "\nIt failed these checks:\n" + "\n".join(f"- {e}" for e in errors) +
                    "\nFix every one of them and answer again.")
    started = time.time()
    response = client.responses.create(
        model=model_name(),
        input=[{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": content}],
        reasoning={"effort": config.LLM_REASONING_EFFORT},
        max_output_tokens=settings["max_output_tokens"],
        text={"format": {"type": "json_schema", "name": "dnb_transition_decision",
                         "schema": schema, "strict": True}},
        timeout=settings["timeout_s"],
    )
    usage = getattr(response, "usage", None)
    tokens_in = getattr(usage, "input_tokens", 0) or 0
    tokens_out = getattr(usage, "output_tokens", 0) or 0
    details = getattr(usage, "output_tokens_details", None)
    record = {"latency_s": round(time.time() - started, 2), "input_tokens": tokens_in,
              "output_tokens": tokens_out,
              "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0,
              "estimated_cost_usd": estimate_cost_usd(tokens_in, tokens_out, model_name())}
    try:
        text = _extract_text(response)
    except ValueError:
        text = ""  # cut off or refused. The call was still billed, so keep its record.
    return text, record


# ---------------------------------------------------------------- the retry loop

def plan_with_llm(outgoing, incoming, tracks, client=None, on_attempt=None):
    """Plan one pair. Returns (plan, attempts).

    The plan is always usable: a valid LLM plan, or the baseline marked "fallback": true
    with the reason. on_attempt(record) runs after every call, so a paid answer is saved
    even if something later goes wrong.
    """
    attempts, pair = [], f"{outgoing['track_id']}_to_{incoming['track_id']}"
    analyses = {a["track_id"]: a for a in (outgoing, incoming)}
    if not llm_enabled():
        return _fallback(outgoing, incoming, tracks, attempts,
                         "LLM_ENABLED is false or no API key is set"), attempts

    prompt, schema = build_prompt(outgoing, incoming, tracks), decision_schema(outgoing,
                                                                               incoming)
    previous, max_attempts = None, PROFILE["llm"]["max_attempts"]
    for number in range(1, max_attempts + 1):
        record = {"pair": pair, "attempt": number, "model": model_name(),
                  "latency_s": None, "input_tokens": 0, "output_tokens": 0,
                  "reasoning_tokens": 0, "estimated_cost_usd": None,
                  "outcome": "", "errors": [], "answer": ""}
        plan, stop = None, None
        try:
            text, usage = ask(prompt, schema, previous, client)
            record.update(usage, answer=text)
            decision = json.loads(text)
            if not isinstance(decision, dict):
                raise ValueError("The answer must be one JSON object.")
            plan = expand_decision(decision, outgoing, incoming, tracks)
            errors, warnings = validate_dnb(plan, analyses)
            errors += check_spans_against_stems(plan, stem_regions_from_cache(list(analyses)))
            plan["warnings"] = warnings
        except json.JSONDecodeError:
            errors = ["The answer was empty, cut off or not valid JSON."]
        except (ValueError, KeyError) as error:
            errors = [str(error)]
        except LLMUnavailable as error:
            errors, stop = [str(error)], "unavailable"
        except Exception as error:  # timeout, network or API error
            # Only the type and status are kept: an API message can quote part of a key.
            status = getattr(error, "status_code", None)
            errors = [f"API error {type(error).__name__}" + (f" ({status})" if status else "")]
            record["outcome"] = "api_error"
            if status in (400, 401, 403, 404):
                stop = "api_error"  # the same request would fail again

        record["errors"] = errors
        if not record["outcome"]:
            record["outcome"] = stop or ("rejected" if errors else "valid")
        attempts.append(record)
        if on_attempt:
            on_attempt(record)
        if not errors:
            plan["llm_attempts"] = number
            return plan, attempts
        if stop:
            break
        if record["outcome"] == "rejected":
            previous = (record["answer"], errors)

    return _fallback(outgoing, incoming, tracks, attempts,
                     f"no valid plan after {len(attempts)} attempt(s); last problem: "
                     + " | ".join(attempts[-1]["errors"])), attempts


def _fallback(outgoing, incoming, tracks, attempts, reason):
    """The baseline plan, clearly marked as a fallback."""
    plan = make_dnb_plan(outgoing, incoming, tracks)
    plan.update(fallback=True, fallback_reason=reason, attempted_planner=PLANNER_NAME,
                llm_attempts=len(attempts))
    return plan

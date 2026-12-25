"""The LLM planner: ask a model for a transition decision, check it, retry, or fall back.

WHAT THE MODEL IS AND IS NOT ASKED FOR.
It is NOT asked for a whole plan. Gain envelopes are arithmetic, and a model that writes
them by hand will sooner or later get one breakpoint wrong and produce a plan that is
rejected for a reason that has nothing to do with musical judgement. Instead it returns a
COMPACT DECISION: which downbeat to leave from, which to come in on, how long, where the
bass swaps and where the vocals hand over, plus its reasoning. Deterministic code then
expands that into the full plan, reusing the baseline planner's own functions.

So the model does the part that needs judgement (listening to the features and choosing
where in the music to mix), and ordinary code does the part that needs to be exactly right.

THE LOOP.
  1. Send the two feature summaries and the rules.
  2. Expand the decision into a plan and run validate.py on it.
  3. If it fails, send the validator's own error messages back and ask again.
  4. Three attempts in total. After that, use the baseline plan and mark fallback: true.
Any API error, timeout, or refusal does the same thing: fall back, record why.

THE KEY. Loaded from .env with python-dotenv, read straight into the client. It is never
printed, logged or copied, and nothing in this module writes it anywhere. The log records
the model name and token counts, never the key.
"""
import json
import os
import time
from pathlib import Path

from djmix import config

# What the model is asked to return. Kept small on purpose: every field is a number or a
# short string, so there is little for it to get syntactically wrong.
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "outgoing_cue_downbeat": {
            "type": "integer",
            "description": "Index into the outgoing track's downbeat list where the "
                           "transition starts. Must be one of the allowed indices given.",
        },
        "incoming_cue_downbeat": {
            "type": "integer",
            "description": "Index into the incoming track's downbeat list where it enters.",
        },
        "length_bars": {
            "type": "integer",
            "description": "Transition length in bars. Must be 8, 16 or 32.",
        },
        "bass_swap_bar": {
            "type": "integer",
            "description": "Bar within the transition (0 to length_bars-1) where the bass "
                           "hands over from the outgoing to the incoming track.",
        },
        "vocal_handover_bar": {
            "type": "integer",
            "description": "Bar within the transition where the outgoing vocals have "
                           "finished and the incoming vocals may begin.",
        },
        "rationale": {
            "type": "string",
            "description": "Two or three sentences on why these choices suit this pair.",
        },
    },
    "required": ["outgoing_cue_downbeat", "incoming_cue_downbeat", "length_bars",
                 "bass_swap_bar", "vocal_handover_bar", "rationale"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are planning one DJ transition between two house/EDM tracks.

You are given, for each track: its tempo, key, and a bar-by-bar summary saying how loud \
each bar is, whether vocals are singing, and whether the bassline is playing. You are also \
given the rules the plan must obey.

Choose where to mix. Return only the compact decision described by the schema.

What makes a good choice:
- Both cue points must be downbeats from the lists of allowed indices you are given.
- Prefer phrase boundaries: house is built in 16-bar phrases, so entering on a multiple \
of 16 bars from the first downbeat usually lands where the music changes.
- THE BASS SWAP IS THE EASIEST THING TO GET WRONG. The bass hands over instantly at \
bass_swap_bar: the outgoing bassline stops and the incoming one takes over. If the \
incoming track's bass is NOT yet playing at that bar, the mix is left with no low end at \
all until it starts. In one measured case this left a 52 dB hole lasting 15 seconds. \
Check the incoming track's bass_active flags and put bass_swap_bar at or after the bar \
where its bass actually starts.
- Vocals from the two tracks must never sound together. Use the vocal_active flags: \
choose vocal_handover_bar so the outgoing track has stopped singing before the incoming \
track starts.
- Energy should not collapse in the middle of the transition.

Be concrete and brief in the rationale. Say which bars you chose and why."""


class LLMUnavailable(Exception):
    """Raised when the LLM cannot be used at all: no key, disabled, or no SDK."""


def load_environment():
    """Load .env into the environment. Never reads or returns its contents."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return bool(load_dotenv(config.ROOT / ".env"))


def llm_enabled():
    """True only if the kill switch is on AND a key is present.

    The value is read from the environment, never printed. A missing or blank key counts
    as disabled, so a fresh checkout falls back to the baseline instead of erroring.
    """
    load_environment()
    switch = os.environ.get("LLM_ENABLED", "").strip().lower()
    if switch in ("false", "0", "no", "off"):
        return False
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return False
    return True


def model_name():
    """Which model to ask for. From .env, else the project default."""
    load_environment()
    return os.environ.get("OPENAI_MODEL", "").strip() or config.LLM_MODEL


def _client():
    """Build an OpenAI client. The key goes straight from the environment into the SDK."""
    try:
        from openai import OpenAI
    except ImportError as error:
        raise LLMUnavailable(f"the openai package is not installed: {error}")
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise LLMUnavailable("OPENAI_API_KEY is not set (looked in the environment and .env)")
    return OpenAI(api_key=key)


def estimate_cost_usd(input_tokens, output_tokens, model=None):
    """Rough cost of one call, from the per-million-token prices in config.

    Marked an ESTIMATE everywhere it is reported: the real figure is whatever OpenAI
    bills, and the prices in config are entered by hand.
    """
    prices = config.LLM_PRICES_USD_PER_MTOK.get(model or config.LLM_MODEL)
    if prices is None:
        return None
    return round(input_tokens / 1e6 * prices["input"] +
                 output_tokens / 1e6 * prices["output"], 6)


def ask_for_decision(prompt, previous_errors=None, model=None, timeout=None,
                     reasoning_effort=None, client=None):
    """Make ONE call to the model. Returns (decision dict, call record dict).

    previous_errors: the validator's messages from the last attempt, sent back so the
    model can correct itself rather than guess again.

    Raises on any API problem; the caller decides whether to retry or fall back.
    """
    model = model or model_name()
    timeout = config.LLM_TIMEOUT_S if timeout is None else timeout
    reasoning_effort = reasoning_effort or config.LLM_REASONING_EFFORT
    client = client or _client()

    user_content = prompt
    if previous_errors:
        user_content += (
            "\n\nYOUR PREVIOUS ANSWER WAS REJECTED. The plan built from it failed these "
            "checks:\n"
            + "\n".join(f"  - {message}" for message in previous_errors)
            + "\n\nFix every one of them and answer again."
        )

    started = time.time()
    response = client.responses.create(
        model=model,
        input=[{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": user_content}],
        reasoning={"effort": reasoning_effort},
        text={"format": {"type": "json_schema", "name": "transition_decision",
                         "schema": DECISION_SCHEMA, "strict": True}},
        timeout=timeout,
    )
    latency = time.time() - started

    text = _extract_text(response)
    decision = json.loads(text)

    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", 0) or 0
    output_tokens = getattr(usage, "output_tokens", 0) or 0
    details = getattr(usage, "output_tokens_details", None)
    reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0

    record = {
        "model": model,
        "reasoning_effort": reasoning_effort,
        "latency_s": round(latency, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "estimated_cost_usd": estimate_cost_usd(input_tokens, output_tokens, model),
    }
    return decision, record


def _extract_text(response):
    """Pull the JSON text out of a Responses API result.

    output_text is the convenient accessor, but it is not always present, so the output
    items are walked as a fallback. Reasoning items carry no text and are skipped.
    """
    text = getattr(response, "output_text", None)
    if text:
        return text
    pieces = []
    for item in getattr(response, "output", []) or []:
        for part in getattr(item, "content", []) or []:
            value = getattr(part, "text", None)
            if value:
                pieces.append(value)
    if not pieces:
        raise ValueError("The model returned no text output.")
    return "".join(pieces)

"""Tests for the LLM planner.

NO NETWORK. Every test uses a fake client, so the suite never calls the API, never needs a
key, and never costs anything. The real API is exercised by running
scripts/plan_llm.py by hand, and its results are recorded in outputs/qa/llm_log.csv.

What is covered: a valid answer, an invalid answer then a successful retry, three failures
then the baseline fallback, a timeout, the LLM_ENABLED kill switch, and a missing key.
"""
import json

import pytest

from djmix import config
from djmix.llm import (LLMUnavailable, ask_for_decision, estimate_cost_usd, llm_enabled,
                       model_name)
from djmix.planners import llm_planner
from djmix.planners.llm_planner import envelopes_from_decision, plan_with_llm
from djmix.plan import gain_at


GOOD_DECISION = {
    "outgoing_cue_downbeat": 40,
    "incoming_cue_downbeat": 16,
    "length_bars": 16,
    "bass_swap_bar": 0,
    "vocal_handover_bar": 4,
    "rationale": "Phrase boundaries; incoming bass already active, so swap at bar 0.",
}


# ---------------------------------------------------------------- fake client

class FakeUsage:
    def __init__(self, input_tokens, output_tokens, reasoning_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.output_tokens_details = type("D", (), {"reasoning_tokens": reasoning_tokens})()


class FakeResponse:
    def __init__(self, payload, input_tokens=1000, output_tokens=100, reasoning_tokens=50):
        self.output_text = json.dumps(payload)
        self.usage = FakeUsage(input_tokens, output_tokens, reasoning_tokens)


class FakeResponses:
    """Returns a queued answer per call, or raises a queued exception."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(answer)


class FakeClient:
    def __init__(self, answers):
        self.responses = FakeResponses(answers)


# ---------------------------------------------------------------- ask_for_decision

def test_a_valid_answer_is_parsed_with_its_token_counts():
    client = FakeClient([GOOD_DECISION])
    decision, record = ask_for_decision("prompt", client=client)
    assert decision == GOOD_DECISION
    assert record["input_tokens"] == 1000
    assert record["output_tokens"] == 100
    assert record["reasoning_tokens"] == 50
    assert record["latency_s"] >= 0


def test_the_call_asks_for_low_reasoning_effort_and_a_json_schema():
    """A reasoning model with high effort would blow the 30 s timeout."""
    client = FakeClient([GOOD_DECISION])
    ask_for_decision("prompt", client=client)
    sent = client.responses.calls[0]
    assert sent["reasoning"] == {"effort": config.LLM_REASONING_EFFORT}
    assert config.LLM_REASONING_EFFORT == "low"
    assert sent["text"]["format"]["type"] == "json_schema"
    assert sent["text"]["format"]["strict"] is True
    assert sent["timeout"] == config.LLM_TIMEOUT_S


def test_no_temperature_is_sent():
    """This model rejects temperature, so it must not be passed at all."""
    client = FakeClient([GOOD_DECISION])
    ask_for_decision("prompt", client=client)
    assert "temperature" not in client.responses.calls[0]


def test_previous_errors_are_sent_back_to_the_model():
    """The retry has to tell the model what was wrong, or it will guess again."""
    client = FakeClient([GOOD_DECISION])
    ask_for_decision("prompt", previous_errors=["bass hole at bar 8"], client=client)
    text = client.responses.calls[0]["input"][1]["content"]
    assert "REJECTED" in text
    assert "bass hole at bar 8" in text


def test_the_cost_estimate_uses_the_configured_prices():
    prices = config.LLM_PRICES_USD_PER_MTOK[config.LLM_MODEL]
    expected = 1e6 / 1e6 * prices["input"] + 1e6 / 1e6 * prices["output"]
    assert estimate_cost_usd(1_000_000, 1_000_000, config.LLM_MODEL) == pytest.approx(expected)


def test_an_unknown_model_has_no_cost_estimate_rather_than_a_wrong_one():
    assert estimate_cost_usd(1000, 100, "some-model-we-have-no-price-for") is None


# ---------------------------------------------------------------- the retry loop

@pytest.fixture
def patched(monkeypatch):
    """Replace the heavy parts so the loop can be tested without audio or network."""
    state = {"expanded": [], "errors_by_call": [], "baseline_built": 0}

    def fake_expand(decision, outgoing_id, incoming_id, tracks, **kwargs):
        state["expanded"].append(decision)
        return {"pair": f"{outgoing_id}_to_{incoming_id}", "planner": "llm",
                "fallback": False, "decision": decision,
                "llm_decision": decision}

    def fake_validate(plan, downbeats_by_track=None, rules=None):
        return state["errors_by_call"].pop(0) if state["errors_by_call"] else []

    def fake_audio_errors(plan):
        return []

    def fake_baseline(outgoing_id, incoming_id, tracks, **kwargs):
        state["baseline_built"] += 1
        return {"pair": f"{outgoing_id}_to_{incoming_id}", "planner": "baseline",
                "fallback": False}

    monkeypatch.setattr(llm_planner, "expand_decision", fake_expand)
    monkeypatch.setattr(llm_planner, "validate", fake_validate)
    monkeypatch.setattr(llm_planner, "available_audio_errors", fake_audio_errors)
    monkeypatch.setattr(llm_planner, "make_baseline_plan", fake_baseline)
    monkeypatch.setattr(llm_planner, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm_planner, "model_name", lambda: "test-model")
    monkeypatch.setattr(llm_planner, "candidate_cue_indices",
                        lambda *a, **k: list(range(8, 80)))
    monkeypatch.setattr(llm_planner, "build_prompt", lambda *a, **k: "prompt")
    return state


def run(client, state, errors_by_call=()):
    state["errors_by_call"] = [list(e) for e in errors_by_call]
    return plan_with_llm("t01", "t02", tracks={}, features={},
                         downbeats_by_track={"t01": [], "t02": []}, client=client)


def test_a_valid_first_answer_is_used_with_no_retry(patched):
    client = FakeClient([GOOD_DECISION])
    plan, attempts = run(client, patched)
    assert plan["planner"] == "llm"
    assert plan["fallback"] is False
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == "valid"
    assert patched["baseline_built"] == 0


def test_an_invalid_answer_is_retried_and_the_second_one_accepted(patched):
    """The validator's message must come back as a retry, not a fallback."""
    client = FakeClient([GOOD_DECISION, GOOD_DECISION])
    plan, attempts = run(client, patched,
                         errors_by_call=[["bass swap at bar 8 leaves a hole"], []])
    assert plan["planner"] == "llm"
    assert plan["fallback"] is False
    assert len(attempts) == 2
    assert attempts[0]["outcome"] == "retry"
    assert "bass swap at bar 8" in attempts[0]["validator_errors"]
    assert attempts[1]["outcome"] == "valid"
    # The second call must have been told what was wrong.
    assert "REJECTED" in client.responses.calls[1]["input"][1]["content"]


def test_three_failures_fall_back_to_the_baseline(patched):
    client = FakeClient([GOOD_DECISION] * 3)
    plan, attempts = run(client, patched,
                         errors_by_call=[["bad"], ["still bad"], ["bad again"]])
    assert plan["planner"] == "baseline"
    assert plan["fallback"] is True
    assert "3 attempts" in plan["fallback_reason"]
    assert plan["attempted_planner"] == "llm"
    assert len(attempts) == 3
    assert attempts[-1]["outcome"] == "failed"
    assert patched["baseline_built"] == 1


def test_exactly_three_attempts_are_made_not_more(patched):
    client = FakeClient([GOOD_DECISION] * 5)
    _, attempts = run(client, patched, errors_by_call=[["bad"]] * 5)
    assert len(attempts) == config.LLM_MAX_ATTEMPTS == 3
    assert len(client.responses.calls) == 3


def test_a_timeout_falls_back_immediately(patched):
    """An API timeout is not worth retrying inside the same run."""
    import openai
    error = openai.APITimeoutError(request=None)
    client = FakeClient([error])
    plan, attempts = run(client, patched)
    assert plan["fallback"] is True
    assert "APITimeoutError" in attempts[0]["outcome"]
    assert "APITimeoutError" in plan["fallback_reason"]
    assert patched["baseline_built"] == 1


def test_any_api_error_falls_back_and_records_the_reason(patched):
    client = FakeClient([RuntimeError("connection reset")])
    plan, attempts = run(client, patched)
    assert plan["fallback"] is True
    assert "connection reset" in plan["fallback_reason"]
    assert attempts[0]["outcome"].startswith("api_error")


def test_a_malformed_answer_falls_back(patched):
    """Bad JSON from the model must not crash the run."""
    class BadResponses:
        def create(self, **kwargs):
            class R:
                output_text = "not json at all"
                usage = FakeUsage(10, 10, 0)
            return R()

    client = type("C", (), {"responses": BadResponses()})()
    plan, _ = run(client, patched)
    assert plan["fallback"] is True


# ---------------------------------------------------------------- the kill switch

def test_llm_enabled_is_false_when_the_switch_is_off(monkeypatch):
    monkeypatch.setattr("djmix.llm.load_environment", lambda: True)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-a-real-key")
    monkeypatch.setenv("LLM_ENABLED", "false")
    assert llm_enabled() is False


def test_llm_enabled_is_false_when_the_key_is_missing(monkeypatch):
    monkeypatch.setattr("djmix.llm.load_environment", lambda: True)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_ENABLED", "true")
    assert llm_enabled() is False


def test_llm_enabled_is_false_when_the_key_is_blank(monkeypatch):
    monkeypatch.setattr("djmix.llm.load_environment", lambda: True)
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    monkeypatch.setenv("LLM_ENABLED", "true")
    assert llm_enabled() is False


def test_the_switch_being_off_means_no_api_call_at_all(monkeypatch, patched):
    """The kill switch must stop the call, not just discard its result."""
    monkeypatch.setattr(llm_planner, "llm_enabled", lambda: False)
    client = FakeClient([GOOD_DECISION])
    plan, attempts = run(client, patched)
    assert plan["fallback"] is True
    assert plan["planner"] == "baseline"
    assert client.responses.calls == []       # nothing was sent
    assert attempts == []


def test_a_missing_key_raises_llm_unavailable_from_the_client(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from djmix.llm import _client
    with pytest.raises(LLMUnavailable, match="OPENAI_API_KEY"):
        _client()


def test_the_model_name_comes_from_the_environment(monkeypatch):
    monkeypatch.setattr("djmix.llm.load_environment", lambda: True)
    monkeypatch.setenv("OPENAI_MODEL", "some-other-model")
    assert model_name() == "some-other-model"


def test_the_model_name_falls_back_to_the_config_default(monkeypatch):
    monkeypatch.setattr("djmix.llm.load_environment", lambda: True)
    monkeypatch.setenv("OPENAI_MODEL", "")
    assert model_name() == config.LLM_MODEL


# ---------------------------------------------------------------- envelopes

def test_the_bass_swap_lands_where_the_decision_put_it():
    envelopes = envelopes_from_decision(16, bass_swap_bar=3, vocal_handover_bar=8)
    assert gain_at(envelopes["outgoing"]["bass"], 2.99) == pytest.approx(1.0)
    assert gain_at(envelopes["outgoing"]["bass"], 3.0) == pytest.approx(0.0)
    assert gain_at(envelopes["incoming"]["bass"], 2.99) == pytest.approx(0.0)
    assert gain_at(envelopes["incoming"]["bass"], 3.0) == pytest.approx(1.0)


def test_a_bass_swap_at_bar_zero_means_the_incoming_bass_is_there_from_the_start():
    """This is what avoided the measured 15 s bass hole on t01 to t02."""
    envelopes = envelopes_from_decision(16, bass_swap_bar=0, vocal_handover_bar=0)
    assert gain_at(envelopes["incoming"]["bass"], 0.0) == pytest.approx(1.0)
    assert gain_at(envelopes["outgoing"]["bass"], 0.0) == pytest.approx(0.0)


def test_the_two_basses_never_overlap_wherever_the_swap_is():
    for swap in range(0, 17):
        envelopes = envelopes_from_decision(16, swap, 8)
        for step in range(0, 1600):
            bar = step / 100.0
            out = gain_at(envelopes["outgoing"]["bass"], bar)
            inc = gain_at(envelopes["incoming"]["bass"], bar)
            assert not (out > 0.0 and inc > 0.0), (swap, bar)


def test_the_vocals_never_overlap_wherever_the_handover_is():
    for handover in range(0, 17):
        envelopes = envelopes_from_decision(16, 8, handover)
        for step in range(0, 1600):
            bar = step / 100.0
            out = gain_at(envelopes["outgoing"]["vocals"], bar)
            inc = gain_at(envelopes["incoming"]["vocals"], bar)
            assert not (out > 0.0 and inc > 0.0), (handover, bar)


# ---------------------------------------------------------------- the schema

def test_the_decision_schema_asks_for_exactly_the_fields_the_planner_uses():
    from djmix.llm import DECISION_SCHEMA
    required = set(DECISION_SCHEMA["required"])
    assert required == {"outgoing_cue_downbeat", "incoming_cue_downbeat", "length_bars",
                        "bass_swap_bar", "vocal_handover_bar", "rationale"}
    assert DECISION_SCHEMA["additionalProperties"] is False


def test_the_prompt_warns_about_the_bass_hole():
    """The one failure mode we measured must be in the instructions."""
    from djmix.llm import SYSTEM_PROMPT
    assert "bass" in SYSTEM_PROMPT.lower()
    assert "52 dB" in SYSTEM_PROMPT or "hole" in SYSTEM_PROMPT.lower()

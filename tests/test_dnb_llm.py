"""Tests for the D&B LLM planner. NO NETWORK: every answer comes from a fake client, and
building a real client fails the test."""
import importlib.util
import json

import pytest

from djmix import config
from djmix.dnb import llm_planner, planner
from djmix.dnb.compare import compare
from djmix.dnb.llm_planner import (REASONS, build_prompt, decision_schema, expand_decision,
                                   plan_with_llm, ranges, summarise,
                                   usable_cues)
from djmix.dnb.planner import dnb_envelopes, make_dnb_plan, switch_envelopes
from djmix.dnb.validate_dnb import low_end_errors, low_end_gaps, solid, validate_dnb
from djmix.plan import gain_at

BAR = 240.0 / 174.0
TRACKS = {t: {"wav": config.TRACKS_WAV_DIR / f"{t}.wav", "title": f"Artist - {t}"}
          for t in ("a", "b")}


def analysis(track_id, bass_spans, drops, bars=160):
    bass = [any(x <= b <= y for x, y in bass_spans) for b in range(bars)]
    return {"track_id": track_id, "bpm": 174.0, "duration_s": bars * BAR,
            "downbeats": [round(i * BAR, 6) for i in range(bars + 1)],
            "bass_active": bass, "drums_active": list(bass), "vocal_active": [False] * bars,
            "levels_dbfs": {s: [-12.0] * bars for s in ("drums", "bass", "other", "vocals")},
            "phrase_origin_bar": 0, "drops_bar": list(drops), "manual_shift": 0,
            "beat_one_position_used": 0, "beat_one": {"confidence": "high"}}


@pytest.fixture
def pair(monkeypatch):
    """Two analyses, with the audio, stems, key and network parts replaced."""
    monkeypatch.setattr(planner, "integrated_lufs", lambda *a: -5.0)
    monkeypatch.setattr(llm_planner, "check_spans_against_stems", lambda *a: [])
    monkeypatch.setattr(llm_planner, "stem_regions_from_cache", lambda *a: {})
    monkeypatch.setattr(llm_planner, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm_planner, "model_name", lambda: config.LLM_MODEL)
    monkeypatch.setattr(llm_planner, "_client",
                        lambda: pytest.fail("a test tried to use the real API"))
    return (analysis("a", [(32, 63), (96, 151)], (32, 96)),
            analysis("b", [(48, 79), (112, 143)], (48, 112)))


def answer(out=96, inc=16, length=32, switch=24, **changes):
    return {"outgoing_cue_bar": out, "incoming_cue_bar": inc, "length_bars": length,
            "bass_switch_bar": switch, **{r: "Because of bar 48." for r in REASONS},
            **changes}


class FakeClient:
    """Gives queued answers. An Exception is raised, a str is sent as it is."""

    def __init__(self, *answers):
        self.answers, self.calls, self.responses = list(answers), [], self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.answers.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = type("U", (), {"input_tokens": 3000, "output_tokens": 500,
                               "output_tokens_details": None})()
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return type("R", (), {"output_text": text, "output": [], "usage": usage})()


# ------------------------------------------------------------- what the model sees

def test_sections_are_numbered_over_the_whole_track(pair):
    sections = summarise(pair[0], "x")["sections"]
    assert [s["section"] for s in sections] == list(range(10))
    assert [s["bars"][0] for s in sections] == list(range(0, 160, 16))
    assert all(x["bars"][1] + 1 == y["bars"][0] for x, y in zip(sections, sections[1:]))


def test_every_drop_and_the_outro_can_be_reached(pair):
    long = analysis("c", [(b, b + 31) for b in range(32, 960, 64)], range(32, 960, 64), 1000)
    incoming = [c["bar"] for c in usable_cues(long, "incoming")]
    outgoing = [c["bar"] for c in usable_cues(long, "outgoing")]
    assert len(incoming) > 40 and len(outgoing) > 40  # nothing cut at 40
    for drop in long["drops_bar"]:
        assert drop - 16 in incoming
    assert outgoing[-1] == 976  # the last phrase line with 16 bars left
    prompt = build_prompt(long, pair[1], TRACKS | {"c": TRACKS["a"]})
    assert '"bar":976' in prompt and "outro_after_last_full_section" in prompt


def test_prompt_has_the_rules_but_no_trace_of_the_baseline(pair):
    prompt = build_prompt(*pair, TRACKS)
    everything = (llm_planner.SYSTEM_PROMPT + prompt
                  + json.dumps(decision_schema(*pair))).lower()
    baseline = make_dnb_plan(*pair, TRACKS)
    assert "baseline" not in everything and "rule-based" not in everything
    assert baseline["rationale"].lower() not in everything
    assert "up to 8 bars without any bassline" in prompt


def test_the_baseline_is_not_built_unless_needed(pair, monkeypatch):
    monkeypatch.setattr(llm_planner, "make_dnb_plan",
                        lambda *a: pytest.fail("baseline built for a valid LLM plan"))
    client = FakeClient(answer())
    assert plan_with_llm(*pair, TRACKS, client)[0]["fallback"] is False
    assert "baseline" not in json.dumps(client.calls[0]["input"]).lower()


def test_ranges_and_solid():
    assert ranges([False, True, True, False, True]) == [[1, 2], [4, 4]]
    assert solid([True, False, True, True], 2) == [False, False, True, True]


# ------------------------------------------------------------- envelopes and decisions

def test_same_choices_as_the_baseline_give_the_same_gains():
    assert switch_envelopes(32, 24) == dnb_envelopes(32)


@pytest.mark.parametrize("length,switch", [(16, 8), (16, 16), (32, 8), (32, 16), (32, 24),
                                           (32, 32)])
def test_only_one_bassline_at_every_allowed_switch(length, switch):
    gains = switch_envelopes(length, switch)
    for step in range(length * 32):
        bar = step / 32
        levels = [gain_at(gains[r]["bass"], bar) for r in ("outgoing", "incoming")]
        assert sorted(levels) == [0.0, 1.0]
        assert levels[1] == (1.0 if bar >= switch else 0.0)
    for role in gains.values():
        for envelope in role.values():
            bars = [b for b, _ in envelope]
            assert bars == sorted(bars) and bars[0] == 0 and bars[-1] == length


@pytest.mark.parametrize("bad,message", [
    (answer(out=97), "outgoing_cue_bar 97"),
    (answer(inc=128), "incoming_cue_bar 128"),
    (answer(length=24), "length_bars 24"),
    (answer(switch=20), "bass_switch_bar 20"),
    (answer(length=16, switch=24), "bass_switch_bar 24"),
    (answer(length_reason="  "), "length_reason is empty"),
    (answer(length="32"), "must be a whole number"),
])
def test_bad_decisions_are_explained(pair, bad, message):
    with pytest.raises(ValueError, match=message):
        expand_decision(bad, *pair, TRACKS)


# ------------------------------------------------------------- low end and double drops

def check(pair, decision):
    plan = expand_decision(decision, *pair, TRACKS)
    analyses = {a["track_id"]: a for a in pair}
    return plan, analyses, validate_dnb(plan, analyses)[0]


def test_an_8_bar_build_up_is_allowed(pair):
    plan, analyses, errors = check(pair, answer())
    assert errors == []
    assert low_end_gaps(plan, analyses) == [(24, 31, True)]


def test_a_16_bar_build_up_is_rejected(pair):
    _, _, errors = check(pair, answer(switch=16))
    assert any("16 bars" in e and "at most 8" in e for e in errors)


def test_a_gap_that_runs_on_after_the_transition_is_counted_in_full(pair):
    # b enters at bar 80 with no bassline until its drop at 112: 24 bars, only 8 inside.
    plan, analyses, errors = check(pair, answer(inc=80, length=16, switch=8))
    assert low_end_gaps(plan, analyses) == [(8, 31, True)]
    assert any("24 bars" in e for e in errors)


def test_a_gap_that_leads_to_no_drop_is_rejected_after_2_bars(pair):
    a, b = pair
    plan, analyses, errors = check(pair, answer())
    assert errors == []
    a["bass_active"][100:102] = [False] * 2
    assert low_end_errors(plan, analyses) == []
    a["bass_active"][102] = False
    assert any("no drop follows" in e for e in low_end_errors(plan, analyses))


def test_one_stray_bass_bar_does_not_hide_a_gap(pair):
    a, _ = pair
    plan, analyses, _ = check(pair, answer())
    a["bass_active"][100:106] = [False, False, True, False, False, False]
    assert (4, 9, False) in low_end_gaps(plan, analyses)


def test_double_drop_is_rejected_but_a_switch_on_the_drop_is_fine(pair):
    _, _, errors = check(pair, answer(inc=32, switch=24))
    assert any("Double drop" in e for e in errors)
    assert check(pair, answer(inc=32, switch=16))[2] == []


# ------------------------------------------------------------- the retry loop

def test_first_answer_accepted(pair):
    client, seen = FakeClient(answer()), []
    plan, attempts = plan_with_llm(*pair, TRACKS, client, seen.append)
    assert (plan["planner"], plan["fallback"], plan["llm_attempts"]) == ("dnb_llm", False, 1)
    assert plan["llm_decision"]["length_reason"] == "Because of bar 48."
    assert attempts == seen and attempts[0]["outcome"] == "valid"
    assert attempts[0]["estimated_cost_usd"] > 0
    sent = client.calls[0]
    assert sent["text"]["format"]["strict"] is True
    assert sent["max_output_tokens"] == 6000 and "temperature" not in sent


def test_errors_go_back_and_the_retry_is_accepted(pair):
    client = FakeClient(answer(switch=16), answer())
    plan, attempts = plan_with_llm(*pair, TRACKS, client)
    assert plan["fallback"] is False and plan["llm_attempts"] == 2
    retry = client.calls[1]["input"][1]["content"]
    assert "REJECTED" in retry and "Low-end gap" in retry and '"bass_switch_bar": 16' in retry
    assert [r["outcome"] for r in attempts] == ["rejected", "valid"]


def test_one_answer_and_three_retries_then_a_marked_fallback(pair):
    client = FakeClient(*[answer(switch=16)] * 5)
    plan, attempts = plan_with_llm(*pair, TRACKS, client)
    assert len(client.calls) == len(attempts) == 4
    assert plan["fallback"] is True and plan["planner"] == "dnb_baseline"
    assert plan["attempted_planner"] == "dnb_llm"
    assert "4 attempt(s)" in plan["fallback_reason"] and "Low-end gap" in plan["fallback_reason"]
    assert all("baseline" not in json.dumps(c["input"]).lower() for c in client.calls)


@pytest.mark.parametrize("junk", ["", "{\"outgoing_cue_bar\": 9", "[1, 2]", "null"])
def test_junk_answers_are_retried_and_their_cost_is_kept(pair, junk):
    plan, attempts = plan_with_llm(*pair, TRACKS, FakeClient(junk, answer()))
    assert plan["fallback"] is False and plan["llm_attempts"] == 2
    assert attempts[0]["outcome"] == "rejected" and attempts[0]["estimated_cost_usd"] > 0


def test_a_timeout_is_retried_with_unknown_cost(pair):
    plan, attempts = plan_with_llm(*pair, TRACKS, FakeClient(TimeoutError("slow"), answer()))
    assert plan["fallback"] is False
    assert attempts[0]["outcome"] == "api_error"
    assert attempts[0]["estimated_cost_usd"] is None


def test_a_refused_key_stops_at_once_and_is_never_logged(pair):
    error = RuntimeError("Incorrect API key provided: sk-secret")
    error.status_code = 401
    client = FakeClient(error)
    plan, attempts = plan_with_llm(*pair, TRACKS, client)
    assert len(client.calls) == 1 and plan["fallback"] is True
    assert "sk-secret" not in json.dumps([plan, attempts])


def test_switched_off_means_no_call(pair, monkeypatch):
    monkeypatch.setattr(llm_planner, "llm_enabled", lambda: False)
    client = FakeClient()
    plan, attempts = plan_with_llm(*pair, TRACKS, client)
    assert client.calls == [] and attempts == [] and plan["fallback"] is True


# ------------------------------------------------------------- comparison and script

def test_compare_marks_what_differs(pair):
    analyses = {a["track_id"]: a for a in pair}
    baseline = make_dnb_plan(*pair, TRACKS)
    cues = {f"{r}_cue_bar": baseline[r]["cue_downbeat_index"] for r in ("outgoing", "incoming")}
    ours = expand_decision({**answer(switch=32), **cues}, *pair, TRACKS)
    rows = {name: same for name, _, _, same in compare(ours, baseline, analyses)}
    assert rows["Bass switch"] == "different"
    assert rows["Outgoing cue"] == rows["Length"] == "same"


def test_a_pair_without_a_baseline_claims_no_comparison(pair):
    analyses = {a["track_id"]: a for a in pair}
    ours = make_dnb_plan(*pair, TRACKS)
    rows = compare(ours, None, analyses)
    assert [r[0] for r in rows] == [r[0] for r in compare(ours, ours, analyses)]
    assert {(base, same) for _, base, _, same in rows} == {("no plan", "")}


@pytest.fixture
def script(pair, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "plan_dnb_llm", config.ROOT / "scripts" / "plan_dnb_llm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    made = {"dnb1": pair[0], "dnb2": pair[1]}
    monkeypatch.setattr(module, "read_tracks", lambda: {
        t: {**TRACKS["a"], "beat1_shift": 0} for t in made})
    monkeypatch.setattr(module, "analyze_track",
                        lambda t, wav, shift, phrase_start_s=None: {**made[t], "track_id": t})
    monkeypatch.setattr(module, "model_name", lambda: config.LLM_MODEL)
    for name in ("PLANS_DIR", "MIXES_DIR", "QA_DIR"):
        monkeypatch.setattr(module, name, tmp_path / name)
    monkeypatch.setattr(module, "CALL_LOG", tmp_path / "QA_DIR" / "calls.jsonl")
    return module


def test_script_makes_no_call_without_a_limit(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "plan_with_llm", lambda *a, **k: pytest.fail("called"))
    monkeypatch.setattr("sys.argv", ["x"])
    script.main()
    assert "No API call was made." in capsys.readouterr().out


def test_script_refuses_a_limit_that_is_too_low(script, monkeypatch):
    monkeypatch.setattr(script, "plan_with_llm", lambda *a, **k: pytest.fail("called"))
    monkeypatch.setattr("sys.argv", ["x", "--pay-up-to", "0.05"])
    with pytest.raises(SystemExit, match="Stopped before any call"):
        script.main()


def test_script_reports_a_fallback_loudly(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "plan_with_llm", lambda a, b, t, on_attempt: plan_with_llm(
        a, b, t, FakeClient(*[answer(switch=16)] * 4), on_attempt))
    monkeypatch.setattr("sys.argv", ["x", "--pay-up-to", "5"])
    script.main()
    assert capsys.readouterr().out.count("*** FALLBACK TO THE FIRST BASELINE") == 2
    assert len(script.CALL_LOG.read_text().splitlines()) == 8
    script.main()  # a fallback does not block a new try, and is not overwritten
    assert sorted(p.name.split("_")[-1] for p in script.PLANS_DIR.iterdir()) == [
        "FALLBACK1.json", "FALLBACK1.json", "FALLBACK2.json", "FALLBACK2.json"]
    monkeypatch.setattr("sys.argv", ["x", "--render"])
    with pytest.raises(SystemExit, match="No accepted LLM plan"):
        script.main()


def test_script_does_not_pay_twice_for_an_accepted_plan(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "plan_with_llm", lambda a, b, t, on_attempt: (
        {"fallback": False, "llm_attempts": 1, "llm_decision": {}}, []))
    monkeypatch.setattr("sys.argv", ["x", "--pay-up-to", "5"])
    script.main()
    monkeypatch.setattr(script, "plan_with_llm", lambda *a, **k: pytest.fail("called"))
    script.main()
    assert capsys.readouterr().out.count("already planned") == 2


def test_script_can_plan_chosen_pairs_and_the_limit_covers_them(script, monkeypatch, capsys):
    monkeypatch.setattr(script, "plan_with_llm", lambda *a, **k: pytest.fail("called"))
    monkeypatch.setattr("sys.argv", ["x", "--pair", "dnb2", "dnb1"])
    script.main()
    shown = capsys.readouterr().out
    assert "dnb2 -> dnb1" in shown and "dnb1 -> dnb2" not in shown
    monkeypatch.setattr("sys.argv", ["x", "--pay-up-to", "0.30", "--pair", "dnb2", "dnb1",
                                     "--pair", "dnb1", "dnb2"])
    with pytest.raises(SystemExit, match="Stopped before any call"):
        script.main()


@pytest.mark.parametrize("cue, lead_in", [(96, 48), (48, 48), (32, 32)])
def test_an_early_mix_point_gets_a_shorter_lead_in(pair, cue, lead_in):
    switch = 8 if cue != 96 else 24
    plan = expand_decision(answer(out=cue, switch=switch), *pair, TRACKS)
    assert plan["transition"]["lead_in_bars"] == lead_in


def test_a_mix_point_with_less_than_32_bars_before_it_is_never_offered(pair):
    assert usable_cues(pair[0], "outgoing")[0]["bar"] == 32
    with pytest.raises(ValueError, match="cannot be used"):
        expand_decision(answer(out=16), *pair, TRACKS)


def test_the_baseline_only_uses_the_shorter_lead_in_when_it_must():
    from djmix.dnb.rolling import rolling_cues
    incoming = analysis("b", [(48, 79)], (48,))
    early = analysis("a", [(32, 63)], (32,))
    both = analysis("a", [(32, 63), (96, 127)], (32, 96))
    assert rolling_cues(early, incoming) == (32, 32)
    assert rolling_cues(both, incoming)[0] == 96  # the later one, as before

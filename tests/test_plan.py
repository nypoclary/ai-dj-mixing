"""Tests for djmix.plan: gain envelopes, the span check, and the shape check.

No audio is read and no planner is run. Plans here are built by hand so each rule can
be tested on its own.
"""
import json

import pytest

from djmix import config
from djmix.plan import (SCHEMA_VERSION, check_plan_shape, check_span_in_one_region,
                        check_spans_against_stems, envelope_bars, gain_at,
                        load_plan, required_span, save_plan, step_bars)


def simple_plan(**overrides):
    """A minimal valid plan, used as the starting point for the tests below."""
    plan = {
        "schema_version": SCHEMA_VERSION,
        "planner": "test",
        "fallback": False,
        "rationale": "",
        "pair": "t01_to_t02",
        "outgoing": {"track_id": "t01", "wav": "x.wav", "bpm": 128.0, "key": None,
                     "cue_s": 100.0, "level_gain": 1.0, "lufs": -12.0},
        "incoming": {"track_id": "t02", "wav": "y.wav", "bpm": 128.0, "key": None,
                     "cue_s": 10.0, "level_gain": 0.5, "lufs": -6.0,
                     "time_stretch_ratio": 1.0},
        "transition": {"length_bars": 16, "lead_in_bars": 8, "lead_out_bars": 8,
                       "bar_seconds": 1.875, "length_seconds": 30.0},
        "gains": {
            "outgoing": {"drums": [[0, 1.0], [16, 0.0]], "other": [[0, 1.0], [16, 0.0]],
                         "bass": [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]],
                         "vocals": [[0, 1.0], [8, 0.0], [16, 0.0]]},
            "incoming": {"drums": [[0, 0.0], [16, 1.0]], "other": [[0, 0.0], [16, 1.0]],
                         "bass": [[0, 0.0], [8, 0.0], [8, 1.0], [16, 1.0]],
                         "vocals": [[0, 0.0], [8, 0.0], [16, 1.0]]},
        },
    }
    for key, value in overrides.items():
        plan[key] = value
    return plan


# ---------------------------------------------------------------- gain_at: fades

def test_straight_line_fade_hits_the_halfway_value():
    assert gain_at([[0, 1.0], [16, 0.0]], 8) == pytest.approx(0.5)


def test_fade_endpoints_are_exact():
    envelope = [[0, 1.0], [16, 0.0]]
    assert gain_at(envelope, 0) == pytest.approx(1.0)
    assert gain_at(envelope, 16) == pytest.approx(0.0)


def test_value_is_held_before_the_first_and_after_the_last_breakpoint():
    """Lead-in and lead-out sit outside the envelope, so the end values carry on."""
    envelope = [[0, 1.0], [16, 0.0]]
    assert gain_at(envelope, -8) == pytest.approx(1.0)
    assert gain_at(envelope, 99) == pytest.approx(0.0)


def test_fractional_bars_are_interpolated():
    assert gain_at([[0, 0.0], [16, 1.0]], 4) == pytest.approx(0.25)
    assert gain_at([[0, 0.0], [16, 1.0]], 12.5) == pytest.approx(12.5 / 16)


def test_single_breakpoint_is_a_constant():
    assert gain_at([[0, 0.7]], -5) == pytest.approx(0.7)
    assert gain_at([[0, 0.7]], 50) == pytest.approx(0.7)


def test_empty_envelope_raises():
    with pytest.raises(ValueError, match="Empty gain envelope"):
        gain_at([], 0)


# ---------------------------------------------------------------- gain_at: instant steps

def test_two_breakpoints_on_the_same_bar_make_an_instant_step():
    """[[0,1],[8,1],[8,0],[16,0]] holds at 1.0, then jumps to 0.0 at bar 8."""
    envelope = [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]
    assert gain_at(envelope, 7.99) == pytest.approx(1.0)
    assert gain_at(envelope, 8) == pytest.approx(0.0)      # the later value wins
    assert gain_at(envelope, 8.01) == pytest.approx(0.0)


def test_a_step_does_not_fade_on_the_way_in():
    """The whole point: no gradual slope before the step, unlike a crossfade."""
    envelope = [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]
    for bar in (0, 2, 4, 6, 7.5):
        assert gain_at(envelope, bar) == pytest.approx(1.0)


def test_step_up_works_the_same_way():
    envelope = [[0, 0.0], [8, 0.0], [8, 1.0], [16, 1.0]]
    assert gain_at(envelope, 7.99) == pytest.approx(0.0)
    assert gain_at(envelope, 8) == pytest.approx(1.0)


def test_step_bars_reports_where_the_renderer_must_ramp():
    """The renderer needs these to smooth a few ms and avoid a click."""
    assert step_bars([[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]) == [8.0]
    assert step_bars([[0, 1.0], [16, 0.0]]) == []


def test_envelope_bars_lists_each_bar_once():
    assert envelope_bars([[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]) == [0.0, 8.0, 16.0]


# ---------------------------------------------------------------- the musical rules

def test_the_two_bass_stems_are_never_both_at_full_gain():
    """The bass swap must hand over instantly, never overlap."""
    plan = simple_plan()
    out_bass = plan["gains"]["outgoing"]["bass"]
    in_bass = plan["gains"]["incoming"]["bass"]
    for step in range(0, 1601):
        bar = step / 100.0
        both_full = gain_at(out_bass, bar) > 0.999 and gain_at(in_bass, bar) > 0.999
        assert not both_full, f"two basses at full gain at bar {bar}"


def test_only_one_bass_is_audible_at_any_moment():
    plan = simple_plan()
    out_bass = plan["gains"]["outgoing"]["bass"]
    in_bass = plan["gains"]["incoming"]["bass"]
    for step in range(0, 1601):
        bar = step / 100.0
        audible = (gain_at(out_bass, bar) > 0.0) + (gain_at(in_bass, bar) > 0.0)
        assert audible <= 1, f"{audible} basses audible at bar {bar}"


def test_vocals_never_overlap():
    plan = simple_plan()
    out_vocals = plan["gains"]["outgoing"]["vocals"]
    in_vocals = plan["gains"]["incoming"]["vocals"]
    for step in range(0, 1601):
        bar = step / 100.0
        both = gain_at(out_vocals, bar) > 0.0 and gain_at(in_vocals, bar) > 0.0
        assert not both, f"both vocals audible at bar {bar}"


def test_drums_crossfade_adds_up_across_the_transition():
    """Drums fade out as the others fade in, so the energy stays roughly steady."""
    plan = simple_plan()
    out_drums = plan["gains"]["outgoing"]["drums"]
    in_drums = plan["gains"]["incoming"]["drums"]
    for bar in (0, 4, 8, 12, 16):
        assert gain_at(out_drums, bar) + gain_at(in_drums, bar) == pytest.approx(1.0)


# ---------------------------------------------------------------- required_span

def test_outgoing_span_covers_the_lead_in_and_the_transition():
    plan = simple_plan()
    start, end = required_span(plan, "outgoing")
    one_bar = 60.0 * 4 / 128.0
    assert start == pytest.approx(100.0 - 8 * one_bar)
    assert end == pytest.approx(100.0 + 16 * one_bar)


def test_incoming_span_covers_the_transition_and_the_lead_out():
    plan = simple_plan()
    start, end = required_span(plan, "incoming")
    one_bar = 60.0 * 4 / 128.0
    assert start == pytest.approx(10.0)
    assert end == pytest.approx(10.0 + 24 * one_bar)


def test_incoming_span_uses_its_own_bar_length_not_the_outgoing_one():
    """The incoming track is stretched later, so its span is in its OWN seconds."""
    plan = simple_plan()
    plan["incoming"]["bpm"] = 120.0  # slower, so its bars are longer
    start, end = required_span(plan, "incoming")
    assert end - start == pytest.approx(24 * 60.0 * 4 / 120.0)


def test_unknown_role_raises():
    with pytest.raises(ValueError, match="Unknown role"):
        required_span(simple_plan(), "sideways")


# ---------------------------------------------------------------- the span check

def test_a_plan_inside_the_separated_regions_passes():
    plan = simple_plan()
    regions = {"t01": (0.0, 250.0), "t02": (0.0, 120.0)}
    assert check_spans_against_stems(plan, regions) == []


def test_a_cue_too_early_for_the_stems_is_caught():
    """The outgoing track needs 8 bars of lead-in before its cue."""
    plan = simple_plan()
    regions = {"t01": (99.0, 250.0), "t02": (0.0, 120.0)}  # stems start after the lead-in
    errors = check_spans_against_stems(plan, regions)
    assert len(errors) == 1
    assert "t01" in errors[0]
    assert "85.00s" in errors[0]  # 100.0 - 8 bars at 128 BPM
    assert "99.00s" in errors[0]


def test_a_span_running_past_the_end_of_the_stems_is_caught():
    plan = simple_plan()
    regions = {"t01": (0.0, 250.0), "t02": (0.0, 30.0)}  # incoming needs 24 bars from 10 s
    errors = check_spans_against_stems(plan, regions)
    assert len(errors) == 1
    assert "t02" in errors[0]
    assert "30.00s" in errors[0]


def test_the_error_names_the_track_and_the_out_of_range_seconds():
    plan = simple_plan()
    regions = {"t01": (0.0, 250.0), "t02": (0.0, 30.0)}
    message = check_spans_against_stems(plan, regions)[0]
    assert "t02" in message
    assert "needs audio up to" in message
    assert "short by" in message
    assert "shorten the transition" in message  # says what to do about it


def test_a_track_with_no_stems_at_all_is_caught_with_the_command_to_run():
    plan = simple_plan()
    errors = check_spans_against_stems(plan, {"t01": (0.0, 250.0)})
    assert len(errors) == 1
    assert "t02" in errors[0]
    assert "separate_all.py" in errors[0]


def test_both_sides_can_fail_at_once():
    plan = simple_plan()
    errors = check_spans_against_stems(plan, {"t01": (150.0, 250.0), "t02": (0.0, 20.0)})
    assert len(errors) == 2


def test_a_span_straddling_two_regions_is_rejected(tmp_path, monkeypatch):
    """t01 is separated as 0-120 and 126.4-246.4. A span crossing the gap has no home."""
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path)
    for name, start, end in [("head", 0.0, 120.0), ("tail", 126.4, 246.4)]:
        folder = tmp_path / "t01" / f"htdemucs_v1_abc_{name}_{start}-{end}"
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps(
            {"region": {"name": name, "start_s": start, "end_s": end}}))

    plan = simple_plan()
    plan["outgoing"]["cue_s"] = 118.0  # lead-in before 120, transition after it
    problem = check_span_in_one_region(plan, "outgoing")
    assert problem is not None
    assert "t01" in problem
    assert "not inside any single separated region" in problem


def test_a_span_inside_one_region_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path)
    folder = tmp_path / "t01" / "htdemucs_v1_abc_tail_126.4-246.4"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(
        {"region": {"name": "tail", "start_s": 126.4, "end_s": 246.4}}))

    plan = simple_plan()
    plan["outgoing"]["cue_s"] = 200.0
    assert check_span_in_one_region(plan, "outgoing") is None


# ---------------------------------------------------------------- shape check

def test_a_good_plan_has_no_shape_errors():
    assert check_plan_shape(simple_plan()) == []


def test_a_disallowed_transition_length_is_rejected():
    plan = simple_plan()
    plan["transition"]["length_bars"] = 12
    errors = check_plan_shape(plan)
    assert any("length_bars" in e and "12" in e for e in errors)


def test_a_gain_above_one_is_rejected():
    plan = simple_plan()
    plan["gains"]["outgoing"]["drums"] = [[0, 1.5], [16, 0.0]]
    assert any("between 0 and 1" in e for e in check_plan_shape(plan))


def test_a_level_gain_above_one_is_rejected():
    plan = simple_plan()
    plan["outgoing"]["level_gain"] = 1.2
    assert any("level_gain" in e for e in check_plan_shape(plan))


def test_breakpoints_out_of_order_are_rejected():
    plan = simple_plan()
    plan["gains"]["incoming"]["drums"] = [[16, 1.0], [0, 0.0]]
    assert any("bar order" in e for e in check_plan_shape(plan))


def test_a_missing_stem_envelope_is_rejected():
    plan = simple_plan()
    del plan["gains"]["incoming"]["bass"]
    assert any("incoming.bass" in e for e in check_plan_shape(plan))


def test_the_wrong_schema_version_is_rejected():
    plan = simple_plan()
    plan["schema_version"] = "99"
    assert any("schema_version" in e for e in check_plan_shape(plan))


def test_a_missing_stretch_ratio_is_rejected():
    plan = simple_plan()
    del plan["incoming"]["time_stretch_ratio"]
    assert any("time_stretch_ratio" in e for e in check_plan_shape(plan))


# ---------------------------------------------------------------- save and load

def test_a_plan_survives_a_round_trip_through_json(tmp_path):
    plan = simple_plan()
    path = save_plan(plan, tmp_path / "p.json")
    assert load_plan(path) == plan

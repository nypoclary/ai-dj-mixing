"""Tests for the D&B baseline based on Vande Veire & De Bie (2018). No audio is used."""
import pytest

from djmix import config
from djmix.dnb import planner
from djmix.dnb.planner import switch_envelopes
from djmix.dnb.rolling import find_high_ends, make_rolling_plan, rolling_cues
from djmix.dnb.validate_dnb import low_end_errors, validate_dnb
from djmix.plan import gain_at

BAR = 240.0 / 174.0
TRACKS = {t: {"wav": config.ROOT / f"{t}.wav"} for t in "ab"}


def analysis(track_id, high_spans, drops, bars=160):
    """high_spans: (first bar, bar after the last) where bass and drums both play."""
    high = [any(a <= b < z for a, z in high_spans) for b in range(bars)]
    return {"track_id": track_id, "bpm": 174.0,
            "downbeats": [i * BAR for i in range(bars + 1)],
            "bass_active": high, "drums_active": list(high), "vocal_active": [False] * bars,
            "phrase_origin_bar": 0, "drops_bar": list(drops), "manual_shift": 0,
            "beat_one_position_used": 0, "beat_one": {"confidence": "high"}}


B = analysis("b", [(48, 80), (112, 144)], (48, 112))


def test_high_ends_are_where_bass_and_drums_stop():
    assert find_high_ends(analysis("a", [(32, 64), (96, 136)], ())) == [64, 136]
    assert find_high_ends(analysis("a", [(96, 160)], ())) == [160]  # the end of the track
    assert find_high_ends(analysis("a", [(32, 40)], ())) == []      # too short to be "high"


def test_cues_follow_the_paper():
    a = analysis("a", [(32, 64), (96, 160)], (32, 96))
    assert rolling_cues(a, B) == (160 - 32, 48 - 16)


def test_a_cue_off_the_16_bar_line_moves_later():
    a = analysis("a", [(96, 136)], (96,))
    assert rolling_cues(a, B)[0] == 112  # not 104


def test_a_pair_without_room_is_refused():
    a = analysis("a", [(96, 160)], (96,))
    with pytest.raises(ValueError, match="no drop"):
        rolling_cues(a, analysis("b", [(8, 40), (140, 160)], (8, 140)))
    with pytest.raises(ValueError, match="no high section"):
        rolling_cues(analysis("a", [(16, 48)], (16,)), B)


def test_the_plan_is_valid_and_switches_the_bass_on_the_drop(monkeypatch):
    monkeypatch.setattr(planner, "integrated_lufs", lambda *a: -5.0)
    a = analysis("a", [(96, 160)], (96,))
    plan = make_rolling_plan(a, B, TRACKS)
    assert validate_dnb(plan, {"a": a, "b": B})[0] == []
    move = plan["transition"]
    assert (move["length_bars"], move["bass_swap_bar"]) == (32, 16)
    assert plan["incoming"]["cue_downbeat_index"] + move["bass_swap_bar"] == 48
    assert plan["planner"] == "dnb_rolling" and plan["fallback"] is False
    # The same fades as an LLM plan with these choices, and the drums as in the paper.
    assert plan["gains"] == switch_envelopes(32, 16)
    drums = {r: [gain_at(plan["gains"][r]["drums"], b) for b in (0, 16, 32)]
             for r in ("outgoing", "incoming")}
    assert drums == {"outgoing": [1.0, 1.0, 0.0], "incoming": [0.0, 1.0, 1.0]}


def test_a_gap_in_the_new_song_breaks_only_the_low_end_rule(monkeypatch):
    """make_dnb_mix.py --allow-low-end-gap may accept this error and no other."""
    monkeypatch.setattr(planner, "integrated_lufs", lambda *a: -5.0)
    a = analysis("a", [(96, 160)], (96,))
    b = analysis("b", [(48, 63), (67, 80), (112, 144)], (48, 112))
    plan = make_rolling_plan(a, b, TRACKS)
    analyses = {"a": a, "b": b}
    errors = validate_dnb(plan, analyses)[0]
    assert len(errors) == 1 and "Low-end gap" in errors[0] and "31 to 34" in errors[0]
    assert errors == low_end_errors(plan, analyses)

"""Tests for djmix.tempo: folding into the BPM band, and the tempo-gap check.

All three of this project's tracks are already between 120 and 128 BPM, so folding
does nothing to them. That means real tracks cannot prove the folding works, and these
tests use made-up tempos instead: half speed, double speed, quarter, and one that
cannot be folded at all.
"""
import pytest

from djmix import config
from djmix.tempo import (bar_seconds, bars_to_seconds, fold_tempo, stretch_ratio,
                         tempo_gap_check, tempo_gap_pct)


# ---------------------------------------------------------------- fold_tempo

def test_tempo_already_in_band_is_unchanged():
    folded, factor = fold_tempo(126.0)
    assert folded == pytest.approx(126.0)
    assert factor == 1.0


def test_half_speed_is_doubled():
    """A beat tracker reading 126 BPM house as 63 BPM is the classic half-time error."""
    folded, factor = fold_tempo(63.0)
    assert folded == pytest.approx(126.0)
    assert factor == 2.0


def test_double_speed_is_halved():
    """And 252 BPM is the same track counted twice as fast."""
    folded, factor = fold_tempo(252.0)
    assert folded == pytest.approx(126.0)
    assert factor == 0.5


def test_quarter_speed_needs_two_doublings():
    folded, factor = fold_tempo(31.5)
    assert folded == pytest.approx(126.0)
    assert factor == 4.0


def test_band_edges_are_included():
    assert fold_tempo(120.0)[0] == pytest.approx(120.0)
    assert fold_tempo(128.0)[0] == pytest.approx(128.0)


def test_tempo_that_cannot_be_folded_raises_with_its_options():
    """100 BPM gives 50, 100, 200, 400 ... and none is in 120-128."""
    with pytest.raises(ValueError, match="cannot be folded"):
        fold_tempo(100.0)


def test_unfoldable_error_names_the_band_and_the_options():
    try:
        fold_tempo(100.0)
    except ValueError as error:
        message = str(error)
    assert "120" in message and "128" in message
    assert "200.0" in message  # one of the options it tried


def test_zero_or_negative_tempo_raises():
    with pytest.raises(ValueError, match="must be positive"):
        fold_tempo(0.0)
    with pytest.raises(ValueError, match="must be positive"):
        fold_tempo(-126.0)


def test_real_project_tempos_are_unchanged_by_folding():
    """The measured tempos of t01, t02 and t04. Folding must leave them alone."""
    for bpm in (127.66, 127.66, 126.32):
        folded, factor = fold_tempo(bpm)
        assert factor == 1.0
        assert folded == pytest.approx(bpm)


# ---------------------------------------------------------------- gap and stretch

def test_identical_tempos_have_no_gap_and_no_stretch():
    assert tempo_gap_pct(127.66, 127.66) == pytest.approx(0.0)
    assert stretch_ratio(127.66, 127.66) == pytest.approx(1.0)


def test_slower_incoming_must_be_sped_up():
    """Outgoing 127.66, incoming 126.32: the incoming track has to play faster."""
    ratio = stretch_ratio(127.66, 126.32)
    assert ratio > 1.0
    assert ratio == pytest.approx(1.0106, abs=1e-4)


def test_faster_incoming_must_be_slowed_down():
    ratio = stretch_ratio(126.32, 127.66)
    assert ratio < 1.0
    assert ratio == pytest.approx(0.9895, abs=1e-4)


def test_the_three_v0_pairs_all_pass_the_gap_check():
    tempos = {"t01": 127.66, "t02": 127.66, "t04": 126.32}
    for outgoing, incoming in config.V0_PAIRS:
        result = tempo_gap_check(tempos[outgoing], tempos[incoming], outgoing, incoming)
        assert result["ok"], result["error"]
        assert result["gap_pct"] < 2.0


def test_a_wide_gap_is_rejected():
    result = tempo_gap_check(128.0, 118.0, "t01", "tXX")
    assert not result["ok"]
    assert result["error"] is not None


def test_rejection_message_names_both_tempos_and_which_track_to_change():
    """When this fails the useful question is 'which track do I swap out?'."""
    result = tempo_gap_check(128.0, 118.0, "t01", "tXX")
    message = result["error"]
    assert "128.00" in message  # the outgoing tempo
    assert "118.00" in message  # the incoming tempo
    assert "t01" in message and "tXX" in message
    assert "Change tXX" in message  # the incoming track is the one that moves
    assert "6%" in message


def test_gap_exactly_on_the_limit_is_allowed():
    """6.0% is 'at most 6%', so it passes; a hair over does not."""
    on_limit = 100.0 * 1.06
    assert tempo_gap_check(100.0, on_limit)["ok"]
    assert not tempo_gap_check(100.0, 100.0 * 1.0601)["ok"]


def test_gap_is_symmetric_in_size_but_not_in_advice():
    """Swapping the roles gives the same gap, but tells you to change the other track."""
    a = tempo_gap_check(128.0, 118.0, "A", "B")
    b = tempo_gap_check(118.0, 128.0, "B", "A")
    assert a["gap_pct"] == pytest.approx(b["gap_pct"], rel=0.1)
    assert "Change B" in a["error"]
    assert "Change A" in b["error"]


# ---------------------------------------------------------------- bar maths

def test_bar_length_at_128_bpm():
    """4 beats at 128 BPM = 1.875 s."""
    assert bar_seconds(128.0) == pytest.approx(1.875)


def test_sixteen_bars_is_about_thirty_seconds():
    assert bars_to_seconds(16, 127.66) == pytest.approx(30.08, abs=0.01)


def test_thirty_two_bars_is_about_one_minute():
    """8 lead-in + 16 transition + 8 lead-out = the '~1 minute excerpt'."""
    total = config.LEAD_IN_BARS + config.DEFAULT_LENGTH_BARS + config.LEAD_OUT_BARS
    assert total == 32
    assert bars_to_seconds(total, 127.66) == pytest.approx(60.16, abs=0.1)

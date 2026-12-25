"""Tests for the rule-based baseline planner.

The planner's two heavy steps (beat tracking and loudness) need real audio, so they are
not run here. These tests cover the decisions the planner makes once it has the numbers:
picking a stable downbeat, turning LUFS into gains, and the shape of the envelopes.

The irregular grids below are copied from the real tracks:
- t01 has a 6.62 s hole at bar 1, where bars are 1.88 s.
- t02's final bar is truncated to 0.94 s.
"""
import numpy as np
import pytest

from djmix import config
from djmix.plan import check_plan_shape, gain_at
from djmix.planners.baseline import (baseline_envelopes, find_stable_downbeat,
                                     level_gains_from_lufs)

BAR = 1.88  # seconds, the bar length of t01 and t02


def steady_downbeats(count, bar=BAR, start=0.0):
    """A perfectly regular downbeat grid."""
    return np.array([start + i * bar for i in range(count)], dtype=float)


# ---------------------------------------------------------------- find_stable_downbeat

def test_a_steady_grid_gives_the_first_downbeat_when_asked_for_first():
    downbeats = steady_downbeats(40)
    assert find_stable_downbeat(downbeats, 0, 24, prefer="first") == 0


def test_a_steady_grid_gives_the_last_usable_downbeat_when_asked_for_last():
    """With 40 downbeats, 8 bars before and 16 after, the last usable index is 23."""
    downbeats = steady_downbeats(40)
    assert find_stable_downbeat(downbeats, 8, 16, prefer="last") == 23


def test_a_hole_near_the_start_pushes_the_first_cue_later():
    """This is t01: beats start at 20.90 s, then a 6.62 s gap at bar 1."""
    downbeats = np.array([20.90, 22.84, 29.46, 30.88], dtype=float)
    downbeats = np.concatenate([downbeats, 30.88 + np.arange(1, 40) * BAR])
    index = find_stable_downbeat(downbeats, 0, 24, prefer="first")
    assert index == 3
    assert downbeats[index] == pytest.approx(30.88)


def test_the_first_downbeat_is_not_chosen_when_the_bars_after_it_are_ragged():
    downbeats = np.array([20.90, 22.84, 29.46, 30.88], dtype=float)
    downbeats = np.concatenate([downbeats, 30.88 + np.arange(1, 40) * BAR])
    assert find_stable_downbeat(downbeats, 0, 24, prefer="first") != 0


def test_a_truncated_final_bar_pushes_the_last_cue_earlier():
    """This is t02: the last bar is 0.94 s instead of 1.88 s."""
    downbeats = list(steady_downbeats(40))
    downbeats.append(downbeats[-1] + BAR / 2)  # half-length final bar
    downbeats = np.array(downbeats)
    index = find_stable_downbeat(downbeats, 8, 16, prefer="last")
    # Index 24 would include the short final bar in its window, so 23 is chosen.
    assert index == 23


def test_tolerance_decides_what_counts_as_steady():
    """A 5% wobble early on is tolerated at the 10% default, but not at 1%.

    Nudging downbeat 3 makes bars 2 and 3 uneven. At 10% that is still "steady", so the
    first downbeat is chosen. At 1% the planner has to start after the wobble instead.
    """
    downbeats = steady_downbeats(40)
    downbeats[3] += 0.05 * BAR
    assert find_stable_downbeat(downbeats, 0, 24, tolerance=0.10, prefer="first") == 0
    assert find_stable_downbeat(downbeats, 0, 24, tolerance=0.01, prefer="first") == 4


def test_a_wobble_with_no_clear_run_after_it_raises_rather_than_guessing():
    """If every possible start overlaps the uneven bars, there is no honest answer."""
    downbeats = steady_downbeats(40)
    downbeats[20] += 0.05 * BAR  # right in the middle, so every 24-bar window hits it
    with pytest.raises(ValueError, match="too irregular"):
        find_stable_downbeat(downbeats, 0, 24, tolerance=0.01, prefer="first")


def test_the_default_tolerance_comes_from_config():
    assert config.STABLE_BAR_TOLERANCE == 0.10


def test_a_track_with_too_few_bars_raises():
    with pytest.raises(ValueError, match="only"):
        find_stable_downbeat(steady_downbeats(5), 8, 16)


def test_a_hopelessly_ragged_grid_raises_with_the_reason():
    ragged = np.cumsum(np.array([0.0] + [BAR * (1 + 0.5 * (i % 2)) for i in range(40)]))
    with pytest.raises(ValueError, match="too irregular"):
        find_stable_downbeat(ragged, 8, 16)


def test_an_unknown_preference_raises():
    with pytest.raises(ValueError, match="prefer"):
        find_stable_downbeat(steady_downbeats(40), 0, 8, prefer="middle")


# ---------------------------------------------------------------- level matching

def test_equal_loudness_leaves_both_tracks_alone():
    gains = level_gains_from_lufs(-10.0, -10.0)
    assert gains["outgoing"] == pytest.approx(1.0)
    assert gains["incoming"] == pytest.approx(1.0)


def test_the_quieter_track_keeps_full_gain():
    """Gains must stay inside 0..1, so the louder track comes down instead."""
    gains = level_gains_from_lufs(-21.6, -7.8)
    assert gains["outgoing"] == pytest.approx(1.0)
    assert gains["incoming"] < 1.0


def test_a_six_db_difference_halves_the_louder_track():
    gains = level_gains_from_lufs(-18.0, -12.0)
    assert gains["incoming"] == pytest.approx(0.5, abs=0.01)


def test_the_real_t04_to_t01_difference_matches_the_plan():
    """t04 -7.82 LUFS against t01 -21.60 LUFS: t04 comes down to about 0.205."""
    gains = level_gains_from_lufs(-7.82, -21.60)
    assert gains["outgoing"] == pytest.approx(0.2047, abs=0.001)
    assert gains["incoming"] == pytest.approx(1.0)


def test_gains_are_always_inside_zero_to_one():
    for outgoing in (-30.0, -20.0, -12.0, -5.0):
        for incoming in (-30.0, -20.0, -12.0, -5.0):
            gains = level_gains_from_lufs(outgoing, incoming)
            for value in gains.values():
                assert 0.0 <= value <= 1.0


def test_at_least_one_track_is_always_at_full_gain():
    """Otherwise the mix would be quieter than it needs to be before normalising."""
    gains = level_gains_from_lufs(-14.0, -9.0)
    assert max(gains.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------- envelopes

def test_the_envelopes_cover_all_four_stems_on_both_sides():
    envelopes = baseline_envelopes(16)
    for role in ("outgoing", "incoming"):
        assert set(envelopes[role]) == {"drums", "bass", "other", "vocals"}


def test_the_bass_swap_is_an_instant_step_at_the_midpoint():
    envelopes = baseline_envelopes(16)
    out_bass = envelopes["outgoing"]["bass"]
    in_bass = envelopes["incoming"]["bass"]
    assert gain_at(out_bass, 7.99) == pytest.approx(1.0)
    assert gain_at(out_bass, 8.0) == pytest.approx(0.0)
    assert gain_at(in_bass, 7.99) == pytest.approx(0.0)
    assert gain_at(in_bass, 8.0) == pytest.approx(1.0)


def test_the_bass_swap_midpoint_follows_the_transition_length():
    for length in (8, 16, 32):
        envelopes = baseline_envelopes(length)
        middle = length / 2.0
        assert gain_at(envelopes["incoming"]["bass"], middle) == pytest.approx(1.0)
        assert gain_at(envelopes["incoming"]["bass"], middle - 0.01) == pytest.approx(0.0)


def test_no_two_basses_and_no_two_vocals_for_every_allowed_length():
    """The two rules that matter most, checked across the whole transition."""
    for length in config.ALLOWED_LENGTHS_BARS:
        envelopes = baseline_envelopes(length)
        for step in range(0, length * 100 + 1):
            bar = step / 100.0
            out_bass = gain_at(envelopes["outgoing"]["bass"], bar)
            in_bass = gain_at(envelopes["incoming"]["bass"], bar)
            assert not (out_bass > 0.0 and in_bass > 0.0), f"two basses at bar {bar}"
            out_vocals = gain_at(envelopes["outgoing"]["vocals"], bar)
            in_vocals = gain_at(envelopes["incoming"]["vocals"], bar)
            assert not (out_vocals > 0.0 and in_vocals > 0.0), f"two vocals at bar {bar}"


def test_every_baseline_gain_is_inside_zero_to_one():
    for length in config.ALLOWED_LENGTHS_BARS:
        envelopes = baseline_envelopes(length)
        for role in ("outgoing", "incoming"):
            for envelope in envelopes[role].values():
                for _, gain in envelope:
                    assert 0.0 <= gain <= 1.0


def test_the_outgoing_track_is_silent_by_the_end_of_the_transition():
    envelopes = baseline_envelopes(16)
    for stem, envelope in envelopes["outgoing"].items():
        assert gain_at(envelope, 16) == pytest.approx(0.0), stem


def test_the_incoming_track_starts_silent():
    envelopes = baseline_envelopes(16)
    for stem, envelope in envelopes["incoming"].items():
        assert gain_at(envelope, 0) == pytest.approx(0.0), stem


def test_a_plan_built_from_these_envelopes_passes_the_shape_check():
    """Guards against the planner and the validator drifting apart."""
    plan = {
        "schema_version": "1", "planner": "baseline", "fallback": False,
        "rationale": "", "pair": "t01_to_t02",
        "outgoing": {"track_id": "t01", "bpm": 127.66, "cue_s": 1.0, "level_gain": 1.0},
        "incoming": {"track_id": "t02", "bpm": 127.66, "cue_s": 1.0, "level_gain": 0.34,
                     "time_stretch_ratio": 1.0},
        "transition": {"length_bars": 16, "lead_in_bars": 8, "lead_out_bars": 8},
        "gains": baseline_envelopes(16),
    }
    assert check_plan_shape(plan) == []


# ---------------------------------------------------------------- the fitted tempo

def test_refine_tempo_recovers_a_known_bar_length():
    """A perfectly regular grid must give back exactly the bar length it was built from."""
    from djmix.tempo import refine_tempo_from_downbeats
    downbeats = steady_downbeats(25, bar=1.8755)
    fit = refine_tempo_from_downbeats(downbeats, 0, 24)
    assert fit["bar_seconds"] == pytest.approx(1.8755, abs=1e-9)
    assert fit["bpm"] == pytest.approx(240 / 1.8755, abs=1e-6)
    assert fit["residual_std_ms"] == pytest.approx(0.0, abs=1e-6)


def test_the_fit_sees_through_grid_quantisation():
    """Beat This writes times on a 20 ms grid. The fitted SLOPE must survive that.

    This is the whole reason the fit exists: a per-bar median inherits the grid error,
    but a line through 25 quantised points recovers the true bar length closely.
    """
    from djmix.tempo import refine_tempo_from_downbeats
    true_bar = 1.8755
    exact = steady_downbeats(25, bar=true_bar)
    quantised = np.round(exact / 0.02) * 0.02  # snap to the 20 ms grid
    fit = refine_tempo_from_downbeats(quantised, 0, 24)
    assert fit["bar_seconds"] == pytest.approx(true_bar, abs=0.0005)
    assert fit["residual_std_ms"] < 15.0


def test_the_fit_needs_at_least_three_downbeats():
    from djmix.tempo import refine_tempo_from_downbeats
    with pytest.raises(ValueError, match="at least 3"):
        refine_tempo_from_downbeats(steady_downbeats(2), 0, 1)


def test_the_fit_records_the_window_it_used():
    from djmix.tempo import refine_tempo_from_downbeats
    downbeats = steady_downbeats(40, start=10.0)
    fit = refine_tempo_from_downbeats(downbeats, 5, 16)
    assert fit["n_downbeats"] == 17
    assert fit["window_start_s"] == pytest.approx(downbeats[5])
    assert fit["window_end_s"] == pytest.approx(downbeats[21])
    assert fit["method"] == "local_least_squares_fit"


def test_every_real_plan_ratio_matches_its_fitted_bar_periods():
    """The stretch ratio must be the ratio of the two FITTED bar lengths.

    This is what stops the renderer inheriting a rounded tempo. Before the fit was added,
    the ratio came from an 8-beat median on a 20 ms grid and was 0.54% wrong on
    t02->t04, which put the two tracks 179 ms apart by the end of the transition.
    """
    from djmix.plan import load_plan
    plans_dir = config.ROOT / "plans" / "baseline"
    paths = sorted(plans_dir.glob("*.json"))
    if not paths:
        pytest.skip("no plans generated yet; run scripts/make_plan.py --all")

    for path in paths:
        plan = load_plan(path)
        out_bar = plan["outgoing"]["bar_seconds"]
        in_bar = plan["incoming"]["bar_seconds"]
        expected = in_bar / out_bar
        assert plan["incoming"]["time_stretch_ratio"] == pytest.approx(expected, rel=1e-4), \
            f"{path.name}: ratio does not match the fitted bar periods"


def test_every_real_plan_records_how_its_tempo_was_measured():
    from djmix.plan import load_plan
    plans_dir = config.ROOT / "plans" / "baseline"
    paths = sorted(plans_dir.glob("*.json"))
    if not paths:
        pytest.skip("no plans generated yet; run scripts/make_plan.py --all")

    for path in paths:
        plan = load_plan(path)
        for role in ("outgoing", "incoming"):
            side = plan[role]
            assert side["tempo_method"] == "local_least_squares_fit"
            fit = side["tempo_fit"]
            assert fit["n_downbeats"] >= 17
            assert fit["window_start_s"] < fit["window_end_s"]
            # The fit must be clean: residuals around the 20 ms grid, not wild.
            assert fit["residual_std_ms"] < 15.0, f"{path.name} {role}"

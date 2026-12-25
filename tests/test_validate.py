"""Tests for djmix.validate.

Built the same way as the qa_beats tests: feed DELIBERATELY BROKEN plans and require each
one to be rejected with a message that says what is wrong. A validator that always passes
is worse than no validator, so most of this file is bad plans.
"""
import numpy as np
import pytest

from djmix import config
from djmix.plan import SCHEMA_VERSION, STEM_NAMES
from djmix.planners.baseline import baseline_envelopes
from djmix.validate import validate

BAR = 1.875  # one bar at 128 BPM


def steady_downbeats(count, bar=BAR, start=0.0):
    return np.array([start + i * bar for i in range(count)], dtype=float)


def good_plan(length_bars=16, bpm=126.0, **overrides):
    """A plan that satisfies every rule, used as the starting point for the bad ones."""
    plan = {
        "schema_version": SCHEMA_VERSION, "planner": "test", "fallback": False,
        "rationale": "", "pair": "tA_to_tB",
        "outgoing": {"track_id": "tA", "wav": "a.wav", "bpm": bpm, "key": None,
                     "cue_s": 20.0 * BAR, "level_gain": 1.0, "lufs": -12.0},
        "incoming": {"track_id": "tB", "wav": "b.wav", "bpm": bpm, "key": None,
                     "cue_s": 4.0 * BAR, "level_gain": 0.5, "lufs": -9.0,
                     "time_stretch_ratio": 1.0},
        "transition": {"length_bars": length_bars, "lead_in_bars": 8, "lead_out_bars": 8,
                       "bar_seconds": 60.0 * 4 / bpm,
                       "length_seconds": length_bars * 60.0 * 4 / bpm},
        "gains": baseline_envelopes(length_bars),
    }
    for key, value in overrides.items():
        plan[key] = value
    return plan


def downbeats():
    """A downbeat grid containing both cue points of good_plan()."""
    return {"tA": steady_downbeats(60), "tB": steady_downbeats(60)}


# ---------------------------------------------------------------- the good plan

def test_a_good_plan_passes():
    assert validate(good_plan(), downbeats()) == []


def test_every_allowed_length_passes():
    for length in config.ALLOWED_LENGTHS_BARS:
        assert validate(good_plan(length_bars=length), downbeats()) == [], length


# ---------------------------------------------------------------- the five bad plans

def test_bad_1_wrong_transition_length_is_rejected():
    """12 bars is not a phrase length house is built from."""
    plan = good_plan()
    plan["transition"]["length_bars"] = 12
    errors = validate(plan, downbeats())
    assert errors
    assert any("12" in e and "allowed" in e for e in errors), errors


def test_bad_2_cue_off_a_downbeat_is_rejected():
    """Nudge the outgoing cue half a bar off the grid."""
    plan = good_plan()
    plan["outgoing"]["cue_s"] = 20.0 * BAR + 0.5 * BAR
    errors = validate(plan, downbeats())
    assert errors
    assert any("downbeat" in e and "outgoing" in e for e in errors), errors


def test_bad_3_overlapping_vocals_are_rejected():
    """Both tracks singing at once: the most obvious mistake in a mix."""
    plan = good_plan()
    plan["gains"]["outgoing"]["vocals"] = [[0, 1.0], [16, 1.0]]
    plan["gains"]["incoming"]["vocals"] = [[0, 1.0], [16, 1.0]]
    errors = validate(plan, downbeats())
    assert errors
    assert any("vocal" in e.lower() for e in errors), errors


def test_bad_4_two_basses_at_full_gain_are_rejected():
    """Crossfading the bass instead of handing it over leaves both up at once."""
    plan = good_plan()
    plan["gains"]["outgoing"]["bass"] = [[0, 1.0], [16, 1.0]]
    plan["gains"]["incoming"]["bass"] = [[0, 1.0], [16, 1.0]]
    errors = validate(plan, downbeats())
    assert errors
    assert any("bass" in e.lower() for e in errors), errors


def test_bad_5_gain_out_of_range_is_rejected():
    """A gain of 1.5 would boost the stem and could clip."""
    plan = good_plan()
    plan["gains"]["outgoing"]["drums"] = [[0, 1.5], [16, 0.0]]
    errors = validate(plan, downbeats())
    assert errors
    assert any("1.5" in e for e in errors), errors


# ---------------------------------------------------------------- more rules

def test_a_level_gain_above_one_is_rejected():
    plan = good_plan()
    plan["incoming"]["level_gain"] = 1.4
    errors = validate(plan, downbeats())
    assert any("level_gain" in e for e in errors), errors


def test_a_negative_gain_is_rejected():
    plan = good_plan()
    plan["gains"]["incoming"]["other"] = [[0, -0.2], [16, 1.0]]
    assert validate(plan, downbeats()), "a negative gain must be rejected"


def test_too_wide_a_tempo_gap_is_rejected():
    plan = good_plan()
    plan["outgoing"]["bpm"] = 128.0
    plan["incoming"]["bpm"] = 120.0  # 6.25% apart
    plan["incoming"]["time_stretch_ratio"] = 128.0 / 120.0
    errors = validate(plan, downbeats())
    assert any("Tempo gap" in e for e in errors), errors


def test_the_gap_error_names_both_tempos_and_both_tracks():
    plan = good_plan()
    plan["outgoing"]["bpm"] = 128.0
    plan["incoming"]["bpm"] = 118.0
    plan["incoming"]["time_stretch_ratio"] = 128.0 / 118.0
    message = [e for e in validate(plan, downbeats()) if "Tempo gap" in e][0]
    assert "128.00" in message and "118.00" in message
    assert "tA" in message and "tB" in message


def test_a_tempo_outside_the_band_is_rejected():
    plan = good_plan(bpm=100.0)
    errors = validate(plan, downbeats())
    assert any("100.00" in e for e in errors), errors


def test_a_stretch_ratio_that_does_not_match_the_tempos_is_rejected():
    """A plan can claim any ratio; it has to be the one the two tempos actually need."""
    plan = good_plan()
    plan["incoming"]["bpm"] = 124.0
    plan["incoming"]["time_stretch_ratio"] = 1.0  # should be 126/124
    errors = validate(plan, downbeats())
    assert any("time_stretch_ratio" in e for e in errors), errors


def test_a_missing_field_is_caught_before_the_rules_run():
    plan = good_plan()
    del plan["incoming"]["cue_s"]
    errors = validate(plan, downbeats())
    assert any("cue_s" in e for e in errors), errors


# ---------------------------------------------------------------- vocal activity

def test_vocals_may_overlap_when_neither_track_is_actually_singing():
    """Gains up but no vocal in those bars is not an overlap, and must not be rejected."""
    plan = good_plan()
    plan["gains"]["outgoing"]["vocals"] = [[0, 1.0], [16, 1.0]]
    plan["gains"]["incoming"]["vocals"] = [[0, 1.0], [16, 1.0]]
    plan["outgoing"]["vocal_active_bars"] = [False] * 16
    plan["incoming"]["vocal_active_bars"] = [False] * 16
    assert validate(plan, downbeats()) == []


def test_vocals_overlapping_where_both_tracks_sing_is_still_rejected():
    plan = good_plan()
    plan["gains"]["outgoing"]["vocals"] = [[0, 1.0], [16, 1.0]]
    plan["gains"]["incoming"]["vocals"] = [[0, 1.0], [16, 1.0]]
    plan["outgoing"]["vocal_active_bars"] = [True] * 16
    plan["incoming"]["vocal_active_bars"] = [True] * 16
    assert validate(plan, downbeats()), "both singing must be rejected"


# ---------------------------------------------------------------- skipped checks say so

def test_without_downbeats_the_cue_rule_is_reported_as_skipped_not_passed():
    """Silently passing a rule that was never checked would be the worst outcome."""
    errors = validate(good_plan(), downbeats_by_track=None)
    assert any("skipped, not passed" in e for e in errors), errors


# ---------------------------------------------------------------- rules.yaml wiring

def test_the_validator_reads_its_thresholds_from_rules_yaml():
    """Changing rules.yaml must change the validator, or it is not a single source."""
    rules = dict(config.RULES)
    rules["allowed_lengths_bars"] = [8, 32]  # 16 no longer allowed
    errors = validate(good_plan(length_bars=16), downbeats(), rules=rules)
    assert any("16" in e and "allowed" in e for e in errors), errors


def test_config_values_come_from_the_rules_file():
    assert config.MAX_TEMPO_GAP_PCT == float(config.RULES["max_tempo_gap_pct"])
    assert config.BPM_MIN == float(config.RULES["bpm_min"])
    assert config.BPM_MAX == float(config.RULES["bpm_max"])
    assert config.ALLOWED_LENGTHS_BARS == tuple(config.RULES["allowed_lengths_bars"])
    assert config.OUTPUT_PEAK_DBFS == float(config.RULES["output_peak_dbfs"])


def test_the_rules_file_is_live_not_a_draft():
    import yaml
    data = yaml.safe_load(config.RULES_FILE.read_text(encoding="utf-8"))
    assert data["status"] == "live"
    assert data["version"] >= 1


# ---------------------------------------------------------------- the BPM band tolerance

def test_the_band_tolerance_is_live_in_the_rules_file():
    assert "bpm_band_tolerance" in config.RULES
    assert config.BPM_BAND_TOLERANCE == float(config.RULES["bpm_band_tolerance"])
    assert config.BPM_MIN_ACCEPTED == config.BPM_MIN - config.BPM_BAND_TOLERANCE
    assert config.BPM_MAX_ACCEPTED == config.BPM_MAX + config.BPM_BAND_TOLERANCE


def test_a_tempo_just_over_the_nominal_ceiling_is_accepted():
    """The real case: t02 measures 128.0268 BPM, a few hundredths above 128.

    Without the tolerance the validator rejected two of the three v0 plans on a rounding
    boundary, even though both tracks are plainly 128 BPM house records.
    """
    plan = good_plan(bpm=128.03)
    plan["incoming"]["time_stretch_ratio"] = 1.0
    errors = [e for e in validate(plan, downbeats()) if "BPM" in e]
    assert errors == [], errors


def test_a_tempo_just_under_the_nominal_floor_is_accepted():
    plan = good_plan(bpm=119.8)
    plan["incoming"]["time_stretch_ratio"] = 1.0
    assert [e for e in validate(plan, downbeats()) if "BPM" in e] == []


def test_the_tolerance_does_not_open_the_band_wide():
    """It absorbs measurement precision, not a track that is genuinely out of scope."""
    for bpm in (128.6, 119.4, 130.0, 115.0):
        plan = good_plan(bpm=bpm)
        plan["incoming"]["time_stretch_ratio"] = 1.0
        errors = [e for e in validate(plan, downbeats()) if "BPM" in e]
        assert errors, f"{bpm} BPM should still be rejected"


def test_the_band_error_still_names_the_nominal_band():
    """The message must quote the project's stated 120-128, not the widened bounds."""
    plan = good_plan(bpm=100.0)
    message = [e for e in validate(plan, downbeats()) if "BPM" in e][0]
    assert "120-128" in message
    assert "tolerance" in message


def test_the_tolerance_is_far_smaller_than_the_tempo_gap_limit():
    """So it can never let through a pair that the gap rule would reject.

    0.5 BPM is about 0.4% at 128 BPM, against a 6% gap limit.
    """
    tolerance_pct = 100.0 * config.BPM_BAND_TOLERANCE / config.BPM_MAX
    assert tolerance_pct < config.MAX_TEMPO_GAP_PCT / 10


def test_the_three_real_plans_pass_every_rule():
    """The plans actually in plans/baseline/, against the live rules file."""
    import numpy as np
    from djmix.plan import load_plan

    plans_dir = config.ROOT / "plans" / "baseline"
    paths = sorted(plans_dir.glob("*.json"))
    if not paths:
        pytest.skip("no plans generated yet; run scripts/make_plan.py --all")

    for path in paths:
        plan = load_plan(path)
        # Downbeats straight from the plan's own cue, so the cue rule is really exercised.
        grid = {}
        for role in ROLES_LOCAL:
            side = plan[role]
            bar = side["bar_seconds"]
            cue = side["cue_s"]
            grid[side["track_id"]] = np.array(
                [cue + i * bar for i in range(-40, 60)], dtype=float)
        errors = validate(plan, downbeats_by_track=grid)
        assert errors == [], f"{path.name}: {errors}"


ROLES_LOCAL = ("outgoing", "incoming")

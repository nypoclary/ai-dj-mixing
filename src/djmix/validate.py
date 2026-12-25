"""Check a transition plan against the rules in rules.yaml.

One entry point: validate(plan) -> list of plain-language errors. An empty list means
the plan is valid. Nothing is raised, because the point of this module is to hand the
errors BACK to whoever wrote the plan: at step 6 the LLM gets them and tries again.

The errors are written to be read by a person and by a language model, so each one says
what is wrong, where, and what the rule is. "Transition length 12 bars is not allowed;
use 8, 16 or 32" is useful; "invalid length" is not.

Every threshold comes from rules.yaml through config. Nothing is hard-coded here, and
nothing always passes: tests/test_validate.py feeds deliberately broken plans and
requires each one to be rejected.
"""
import numpy as np

from djmix import config
from djmix.plan import ROLES, STEM_NAMES, check_plan_shape, gain_at
from djmix.tempo import fold_tempo, tempo_gap_pct

# How finely the gain envelopes are sampled when checking the stem rules. A step lasts
# one sample, so checking only at the breakpoints would miss what happens between them.
CHECK_STEPS_PER_BAR = 32


def validate(plan, downbeats_by_track=None, rules=None):
    """Check a plan against every rule. Returns a list of error strings, empty if valid.

    downbeats_by_track: {track_id: downbeat times}. Needed for the "cue on a downbeat"
    rule. If it is not given, that rule is SKIPPED and a note says so, rather than
    silently passing.
    """
    rules = config.RULES if rules is None else rules

    # Shape first: without the right fields the rules cannot be checked at all.
    errors = list(check_plan_shape(plan))
    if errors:
        return errors

    errors += _check_length(plan, rules)
    errors += _check_gain_range(plan, rules)
    errors += _check_bass(plan, rules)
    errors += _check_vocals(plan, rules)
    errors += _check_tempo(plan, rules)
    errors += _check_cues_on_downbeats(plan, downbeats_by_track, rules)
    errors += _check_key(plan, rules)
    return errors


def _check_length(plan, rules):
    """The transition must be one of the allowed phrase lengths."""
    allowed = list(rules["allowed_lengths_bars"])
    length = plan["transition"]["length_bars"]
    if length not in allowed:
        pretty = ", ".join(str(n) for n in allowed[:-1]) + f" or {allowed[-1]}"
        return [f"Transition length {length} bars is not allowed; use {pretty} bars. "
                "House and EDM are built from phrases of these lengths, so a transition "
                "of any other length starts or ends mid-phrase."]
    return []


def _check_gain_range(plan, rules):
    """Every gain, in every envelope and every level_gain, must be inside 0..1."""
    low, high = float(rules["gain_min"]), float(rules["gain_max"])
    errors = []
    for role in ROLES:
        level = float(plan[role]["level_gain"])
        if not low <= level <= high:
            errors.append(
                f"{role} level_gain is {level}, outside the allowed range {low} to {high}. "
                "A gain above 1 boosts the track and can clip; below 0 is meaningless.")
        for stem in STEM_NAMES:
            for bar, gain in plan["gains"][role][stem]:
                if not low <= float(gain) <= high:
                    errors.append(
                        f"{role} {stem} gain is {gain} at bar {bar}, outside the allowed "
                        f"range {low} to {high}.")
    return errors


def _sample_bars(plan):
    """The bar positions at which the stem rules are checked."""
    length = plan["transition"]["length_bars"]
    # The transition covers bars 0 to length-1. Bar `length` is the first bar AFTER it,
    # where the outgoing track is already silent, so the endpoint is excluded.
    return np.linspace(0.0, float(length), length * CHECK_STEPS_PER_BAR, endpoint=False)


def _check_bass(plan, rules):
    """At no moment may more than one bass stem be at full gain."""
    limit = int(rules["max_full_gain_bass"])
    full = float(rules["bass_full_gain_threshold"])
    outgoing = plan["gains"]["outgoing"]["bass"]
    incoming = plan["gains"]["incoming"]["bass"]

    for bar in _sample_bars(plan):
        count = sum(1 for envelope in (outgoing, incoming)
                    if gain_at(envelope, bar) >= full)
        if count > limit:
            return [
                f"Both bass stems are at full gain at bar {bar:g} "
                f"(outgoing {gain_at(outgoing, bar):.3f}, "
                f"incoming {gain_at(incoming, bar):.3f}), but at most {limit} may be. "
                "Two basslines at once fight each other and sound muddy; hand over "
                "instantly instead of crossfading the bass."]
    return []


def _check_vocals(plan, rules):
    """Vocals from the two tracks must never be audible at the same moment.

    Two things can make a vocal inaudible: the plan turning its gain down, or the track
    simply not singing in that bar. If vocal activity is recorded in the plan it is used,
    so a bar where neither track has a vocal is never counted as an overlap.
    """
    if rules.get("allow_vocal_overlap", False):
        return []
    audible = float(rules["audible_gain_threshold"])
    outgoing = plan["gains"]["outgoing"]["vocals"]
    incoming = plan["gains"]["incoming"]["vocals"]
    length = plan["transition"]["length_bars"]

    activity = {role: plan[role].get("vocal_active_bars") for role in ROLES}

    for bar in _sample_bars(plan):
        out_gain = gain_at(outgoing, bar)
        in_gain = gain_at(incoming, bar)
        if out_gain <= audible or in_gain <= audible:
            continue
        # Both are turned up. Is either track actually singing there?
        if _has_vocal(activity["outgoing"], bar) and _has_vocal(activity["incoming"], bar):
            return [
                f"Both tracks' vocals are audible at bar {bar:g} "
                f"(outgoing gain {out_gain:.3f}, incoming gain {in_gain:.3f}) and both "
                "tracks are singing there. Two voices at once is the most obvious mistake "
                "in a mix: fade one out before the other comes in."]
        if activity["outgoing"] is None or activity["incoming"] is None:
            # No activity data, so gains alone decide: both up means overlap.
            return [
                f"Both tracks' vocal stems are audible at bar {bar:g} "
                f"(outgoing gain {out_gain:.3f}, incoming gain {in_gain:.3f}). "
                "Vocals must not overlap. (No vocal activity data was given, so this is "
                "judged on the gains alone.)"]
    _ = length
    return []


def _has_vocal(active_bars, bar):
    """True if the track is singing at this bar. True when no data is available."""
    if active_bars is None:
        return True
    index = int(np.floor(bar))
    if index < 0 or index >= len(active_bars):
        return True  # outside what was measured: assume it might sing
    return bool(active_bars[index])


def _check_tempo(plan, rules):
    """The tempo gap must be within the limit and both tempos inside the BPM band."""
    errors = []
    outgoing_bpm = float(plan["outgoing"]["bpm"])
    incoming_bpm = float(plan["incoming"]["bpm"])

    limit = float(rules["max_tempo_gap_pct"])
    gap = tempo_gap_pct(outgoing_bpm, incoming_bpm)
    if gap > limit:
        errors.append(
            f"Tempo gap is {gap:.2f}% between {plan['outgoing']['track_id']} "
            f"({outgoing_bpm:.2f} BPM) and {plan['incoming']['track_id']} "
            f"({incoming_bpm:.2f} BPM), above the {limit:.0f}% limit. Matching them would "
            "need a stretch too large to sound natural; change the incoming track.")

    # The nominal band is what the project claims; a measured tempo is judged against it
    # plus a tolerance, because the fitted tempo carries real decimal precision that a
    # hand-written round number was not built to allow for. See rules.yaml.
    nominal_low, nominal_high = float(rules["bpm_min"]), float(rules["bpm_max"])
    tolerance = float(rules.get("bpm_band_tolerance", 0.0))
    low, high = nominal_low - tolerance, nominal_high + tolerance

    for role in ROLES:
        bpm = float(plan[role]["bpm"])
        try:
            folded, _ = fold_tempo(bpm, low, high)
        except ValueError:
            errors.append(
                f"{role} track {plan[role]['track_id']} is {bpm:.2f} BPM, which cannot be "
                f"folded into {nominal_low:.0f}-{nominal_high:.0f} BPM (+/-{tolerance} "
                "tolerance) by halving or doubling. This project is for 4/4 house and EDM "
                "in that band.")
            continue
        if abs(folded - bpm) > 1e-6:
            errors.append(
                f"{role} track {plan[role]['track_id']} is {bpm:.2f} BPM, outside the "
                f"{nominal_low:.0f}-{nominal_high:.0f} BPM band (+/-{tolerance} tolerance). "
                f"It folds to {folded:.2f} BPM, so the plan should use the folded tempo.")

    # The stretch ratio must match the two tempos it claims to reconcile.
    ratio = float(plan["incoming"]["time_stretch_ratio"])
    expected = outgoing_bpm / incoming_bpm
    if abs(ratio - expected) > 1e-3:
        errors.append(
            f"time_stretch_ratio is {ratio:.6f} but the two tempos "
            f"({outgoing_bpm:.3f} and {incoming_bpm:.3f} BPM) need {expected:.6f}. "
            "The incoming track would not line up with the outgoing one.")
    return errors


def _check_cues_on_downbeats(plan, downbeats_by_track, rules):
    """Both cue points must land on a real downbeat of their own track."""
    if not rules.get("start_on_downbeat", True):
        return []
    if downbeats_by_track is None:
        return ["NOTE: cue points were not checked against the downbeat grid, because no "
                "downbeat data was given. This rule was skipped, not passed."]

    tolerance_s = float(rules["downbeat_tolerance_ms"]) / 1000.0
    errors = []
    for role in ROLES:
        track_id = plan[role]["track_id"]
        cue = float(plan[role]["cue_s"])
        downbeats = downbeats_by_track.get(track_id)
        if downbeats is None or len(downbeats) == 0:
            errors.append(f"No downbeats available for {role} track {track_id}, so its cue "
                          "point could not be checked.")
            continue
        downbeats = np.asarray(downbeats, dtype=float)
        index = int(np.argmin(np.abs(downbeats - cue)))
        nearest = float(downbeats[index])
        difference_ms = abs(cue - nearest) * 1000.0
        if difference_ms > float(rules["downbeat_tolerance_ms"]):
            errors.append(
                f"{role} cue for {track_id} is {cue:.3f}s, which is {difference_ms:.1f} ms "
                f"from the nearest downbeat ({nearest:.3f}s, downbeat #{index}). "
                "A transition must start exactly on a downbeat, or the two tracks' bars "
                "never line up.")
        _ = tolerance_s
    return errors


def _check_key(plan, rules):
    """Key clash, only if rules.yaml turns it on. Off in v0, and the note says why."""
    if not rules.get("enforce_key_clash", False):
        return []
    from djmix.analyze.key import clash_score

    outgoing_key = plan["outgoing"].get("key")
    incoming_key = plan["incoming"].get("key")
    if not outgoing_key or not incoming_key:
        return ["Key clash is enforced but one of the tracks has no key in the plan."]

    limit = int(rules["max_key_clash"])
    score = clash_score(outgoing_key, incoming_key)
    if score > limit:
        return [f"Keys {outgoing_key} and {incoming_key} have a clash score of {score}, "
                f"above the limit of {limit}. They are too far apart on the Camelot wheel "
                "to mix without sounding dissonant."]
    return []

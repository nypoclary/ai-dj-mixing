"""Turn an LLM decision into a full transition plan, with retries and a baseline fallback.

The model returns a compact decision (see djmix.llm). Everything here is deterministic:
the same decision always expands to the same plan. That keeps the unreliable part of the
system as small as possible and leaves the arithmetic to ordinary code.
"""
import json

import numpy as np

from djmix import config
from djmix.analyze.beats import get_beats, tempo_bpm
from djmix.llm import (LLMUnavailable, ask_for_decision, estimate_cost_usd, llm_enabled,
                       model_name)
from djmix.plan import (SCHEMA_VERSION, check_span_in_one_region, required_span,
                       stem_region_spans)
from djmix.planners.baseline import (_fit_record, find_stable_downbeat, integrated_lufs,
                                     level_gains_from_lufs, make_baseline_plan)
from djmix.tempo import refine_tempo_from_downbeats, tempo_gap_check
from djmix.validate import validate

PLANNER_NAME = "llm"
MAX_CANDIDATES_SHOWN = 40


# ---------------------------------------------------------------- envelopes

def envelopes_from_decision(length_bars, bass_swap_bar, vocal_handover_bar):
    """Gain envelopes built from the model's two handover points.

    Same shape as the baseline's, but the bass swap and the vocal handover sit where the
    model put them instead of always at the midpoint. Two breakpoints on one bar mean an
    instant step (see djmix.plan); the renderer ramps 5 ms there so it does not click.
    """
    swap = float(bass_swap_bar)
    handover = float(vocal_handover_bar)
    return {
        "outgoing": {
            "drums": [[0, 1.0], [length_bars, 0.0]],
            "other": [[0, 1.0], [length_bars, 0.0]],
            "bass": [[0, 1.0], [swap, 1.0], [swap, 0.0], [length_bars, 0.0]],
            "vocals": [[0, 1.0], [handover, 0.0], [length_bars, 0.0]],
        },
        "incoming": {
            "drums": [[0, 0.0], [length_bars, 1.0]],
            "other": [[0, 0.0], [length_bars, 1.0]],
            "bass": [[0, 0.0], [swap, 0.0], [swap, 1.0], [length_bars, 1.0]],
            "vocals": [[0, 0.0], [handover, 0.0], [length_bars, 1.0]],
        },
    }


# ---------------------------------------------------------------- candidate cues

def candidate_cue_indices(downbeats, track_id, bars_before, bars_after, role,
                          length_bars, lead_in_bars, lead_out_bars):
    """Which downbeat indices are usable as a cue for this track.

    A candidate must have a regular run of bars around it AND the audio it needs must sit
    inside one separated stem region. Giving the model only usable indices means it cannot
    waste an attempt on a cue that was never renderable.
    """
    downbeats = np.asarray(downbeats, dtype=float)
    gaps = np.diff(downbeats)
    if len(gaps) < bars_before + bars_after:
        return []
    median_bar = float(np.median(gaps))
    tolerance = config.STABLE_BAR_TOLERANCE
    regions = stem_region_spans(track_id)

    candidates = []
    for index in range(bars_before, len(downbeats) - bars_after):
        window = gaps[index - bars_before:index + bars_after]
        if not np.all(np.abs(window - median_bar) <= tolerance * median_bar):
            continue
        cue = float(downbeats[index])
        if role == "outgoing":
            start = cue - lead_in_bars * median_bar
            end = cue + length_bars * median_bar
        else:
            start = cue
            end = cue + (length_bars + lead_out_bars) * median_bar
        if any(rs - 1e-6 <= start and end <= re + 1e-6 for rs, re in regions):
            candidates.append(index)
    return candidates


# ---------------------------------------------------------------- the prompt

def build_prompt(outgoing_id, incoming_id, features, candidates, rules=None):
    """Assemble what the model sees: both feature summaries, the rules, the candidates."""
    rules = config.RULES if rules is None else rules

    def summarise(track_id):
        summary = features[track_id]
        bars = []
        for region in summary["regions"]:
            for bar in region["bars"]:
                bars.append({
                    "bar": bar["bar"],
                    "t": bar["start_s"],
                    "energy_dbfs": bar["energy_dbfs"],
                    "vocal": 1 if bar["vocal_active"] else 0,
                    "bass": 1 if bar["bass_active"] else 0,
                })
        return {
            "track_id": track_id,
            "artist_title": f"{summary['artist']} - {summary['title']}",
            "bpm": summary["bpm_coarse"],
            "key": summary["key"]["name"],
            "camelot": summary["key"]["camelot"],
            "key_confidence": summary["key"]["confidence"],
            "key_note": "key is NOT verified against published keys",
            "sections_16bar": [
                {"block": block["index"], "start_bar": block["start_bar"],
                 "start_s": block["start_s"]}
                for region in summary["regions"] for block in region["sections_16bar"]
            ],
            "bars": bars,
        }

    rules_text = {
        "allowed_lengths_bars": list(rules["allowed_lengths_bars"]),
        "start_on_downbeat": rules["start_on_downbeat"],
        "max_full_gain_bass": rules["max_full_gain_bass"],
        "allow_vocal_overlap": rules["allow_vocal_overlap"],
        "gain_min": rules["gain_min"],
        "gain_max": rules["gain_max"],
        "max_tempo_gap_pct": rules["max_tempo_gap_pct"],
        "bpm_band": [rules["bpm_min"], rules["bpm_max"]],
        "bpm_band_tolerance": rules.get("bpm_band_tolerance", 0.0),
    }

    return (
        f"OUTGOING TRACK (you mix OUT of this one):\n"
        f"{json.dumps(summarise(outgoing_id), indent=1)}\n\n"
        f"INCOMING TRACK (you mix INTO this one):\n"
        f"{json.dumps(summarise(incoming_id), indent=1)}\n\n"
        f"RULES THE PLAN MUST OBEY:\n{json.dumps(rules_text, indent=1)}\n\n"
        f"ALLOWED CUE DOWNBEAT INDICES.\n"
        f"These are the only cues that are both on a steady part of the beat grid and "
        f"inside the audio that has been prepared. Choose one from each list.\n"
        f"  outgoing ({outgoing_id}): {candidates['outgoing'][:MAX_CANDIDATES_SHOWN]}"
        f"{' ...' if len(candidates['outgoing']) > MAX_CANDIDATES_SHOWN else ''}\n"
        f"  incoming ({incoming_id}): {candidates['incoming'][:MAX_CANDIDATES_SHOWN]}"
        f"{' ...' if len(candidates['incoming']) > MAX_CANDIDATES_SHOWN else ''}\n\n"
        f"'bar' in the summaries is an index into that track's own downbeat list, so a "
        f"cue index refers to the same numbering. 'vocal' and 'bass' are 1 when that stem "
        f"is audible in the bar.\n"
    )


# ---------------------------------------------------------------- expansion

def expand_decision(decision, outgoing_id, incoming_id, tracks, lead_in_bars=None,
                    lead_out_bars=None):
    """Turn a compact decision into a full plan. Deterministic.

    Raises ValueError if the decision is unusable (a cue index out of range, a bass swap
    outside the transition). Those become validator-style messages for the retry.
    """
    lead_in_bars = config.LEAD_IN_BARS if lead_in_bars is None else lead_in_bars
    lead_out_bars = config.LEAD_OUT_BARS if lead_out_bars is None else lead_out_bars

    length_bars = int(decision["length_bars"])
    if length_bars not in config.ALLOWED_LENGTHS_BARS:
        raise ValueError(
            f"length_bars {length_bars} is not allowed; "
            f"use one of {list(config.ALLOWED_LENGTHS_BARS)}.")

    swap = int(decision["bass_swap_bar"])
    handover = int(decision["vocal_handover_bar"])
    for name, value in (("bass_swap_bar", swap), ("vocal_handover_bar", handover)):
        if not 0 <= value <= length_bars:
            raise ValueError(
                f"{name} is {value}, which is outside the transition "
                f"(it must be between 0 and {length_bars}).")

    sides = {}
    for role, track_id, index in (("outgoing", outgoing_id,
                                   int(decision["outgoing_cue_downbeat"])),
                                  ("incoming", incoming_id,
                                   int(decision["incoming_cue_downbeat"]))):
        wav = tracks[track_id]["wav"]
        beats, downbeats = get_beats(wav, track_id=track_id)
        bars_before = lead_in_bars if role == "outgoing" else 0
        bars_after = length_bars if role == "outgoing" else length_bars + lead_out_bars
        if not bars_before <= index < len(downbeats) - bars_after:
            raise ValueError(
                f"{role} cue downbeat index {index} is out of range for {track_id}; "
                f"it must be between {bars_before} and {len(downbeats) - bars_after - 1}.")

        coarse_bpm = float(tempo_bpm(beats, 1, 8))
        fit = refine_tempo_from_downbeats(
            downbeats,
            start_index=index - bars_before,
            bars=bars_before + bars_after,
        )
        sides[role] = {
            "track_id": track_id,
            "wav": str(wav),
            "rel_wav": str(tracks[track_id]["wav"].resolve().relative_to(
                config.ROOT).as_posix()),
            "cue_s": float(downbeats[index]),
            "cue_index": index,
            "bpm": fit["bpm"],
            "bar_seconds": fit["bar_seconds"],
            "fit": fit,
            "coarse_bpm": coarse_bpm,
        }

    gap = tempo_gap_check(sides["outgoing"]["bpm"], sides["incoming"]["bpm"],
                          outgoing_id=outgoing_id, incoming_id=incoming_id)
    if not gap["ok"]:
        raise ValueError(gap["error"])

    plan = {
        "schema_version": SCHEMA_VERSION,
        "planner": PLANNER_NAME,
        "fallback": False,
        "rationale": str(decision.get("rationale", "")).strip(),
        "pair": f"{outgoing_id}_to_{incoming_id}",
        "llm_decision": {
            "outgoing_cue_downbeat": sides["outgoing"]["cue_index"],
            "incoming_cue_downbeat": sides["incoming"]["cue_index"],
            "length_bars": length_bars,
            "bass_swap_bar": swap,
            "vocal_handover_bar": handover,
        },
        "outgoing": {
            "track_id": outgoing_id,
            "wav": sides["outgoing"]["rel_wav"],
            "bpm": round(sides["outgoing"]["bpm"], 4),
            "bar_seconds": round(sides["outgoing"]["bar_seconds"], 6),
            "tempo_method": sides["outgoing"]["fit"]["method"],
            "tempo_fit": _fit_record(sides["outgoing"]["fit"],
                                     sides["outgoing"]["coarse_bpm"]),
            "key": None,
            "cue_s": round(sides["outgoing"]["cue_s"], 3),
            "cue_downbeat_index": sides["outgoing"]["cue_index"],
            "level_gain": 1.0,
            "lufs": None,
        },
        "incoming": {
            "track_id": incoming_id,
            "wav": sides["incoming"]["rel_wav"],
            "bpm": round(sides["incoming"]["bpm"], 4),
            "bar_seconds": round(sides["incoming"]["bar_seconds"], 6),
            "tempo_method": sides["incoming"]["fit"]["method"],
            "tempo_fit": _fit_record(sides["incoming"]["fit"],
                                     sides["incoming"]["coarse_bpm"]),
            "key": None,
            "cue_s": round(sides["incoming"]["cue_s"], 3),
            "cue_downbeat_index": sides["incoming"]["cue_index"],
            "level_gain": 1.0,
            "lufs": None,
            "time_stretch_ratio": round(gap["stretch_ratio"], 6),
        },
        "transition": {
            "length_bars": length_bars,
            "lead_in_bars": lead_in_bars,
            "lead_out_bars": lead_out_bars,
            "bar_seconds": round(sides["outgoing"]["bar_seconds"], 6),
            "length_seconds": round(length_bars * sides["outgoing"]["bar_seconds"], 3),
            "tempo_gap_pct": round(gap["gap_pct"], 3),
        },
        "gains": envelopes_from_decision(length_bars, swap, handover),
    }

    # Loudness, over exactly the span each track plays. Same method as the baseline.
    lufs = {}
    for role in ("outgoing", "incoming"):
        start, end = required_span(plan, role)
        lufs[role] = integrated_lufs(sides[role]["wav"], start, end)
    gains = level_gains_from_lufs(lufs["outgoing"], lufs["incoming"])
    for role in ("outgoing", "incoming"):
        plan[role]["lufs"] = round(lufs[role], 2)
        plan[role]["level_gain"] = round(gains[role], 4)
    return plan


# ---------------------------------------------------------------- the retry loop

def plan_with_llm(outgoing_id, incoming_id, tracks, features, downbeats_by_track,
                  max_attempts=None, client=None):
    """Plan one pair with the LLM. Returns (plan, attempts).

    attempts is a list of records, one per call, for the log. The returned plan is always
    usable: either a valid LLM plan, or the baseline plan with fallback set to true.
    """
    max_attempts = config.LLM_MAX_ATTEMPTS if max_attempts is None else max_attempts
    attempts = []

    if not llm_enabled():
        return _fallback(outgoing_id, incoming_id, tracks, attempts,
                         "LLM_ENABLED is false or no API key is set"), attempts

    length_bars = config.DEFAULT_LENGTH_BARS
    candidates = {
        "outgoing": candidate_cue_indices(
            downbeats_by_track[outgoing_id], outgoing_id,
            config.LEAD_IN_BARS, length_bars, "outgoing",
            length_bars, config.LEAD_IN_BARS, config.LEAD_OUT_BARS),
        "incoming": candidate_cue_indices(
            downbeats_by_track[incoming_id], incoming_id,
            0, length_bars + config.LEAD_OUT_BARS, "incoming",
            length_bars, config.LEAD_IN_BARS, config.LEAD_OUT_BARS),
    }
    if not candidates["outgoing"] or not candidates["incoming"]:
        return _fallback(outgoing_id, incoming_id, tracks, attempts,
                         "no usable cue points to offer the model"), attempts

    prompt = build_prompt(outgoing_id, incoming_id, features, candidates)
    previous_errors = None

    for attempt in range(1, max_attempts + 1):
        record = {"pair": f"{outgoing_id}_to_{incoming_id}", "attempt": attempt,
                  "model": model_name(), "reasoning_effort": config.LLM_REASONING_EFFORT,
                  "latency_s": None, "input_tokens": 0, "output_tokens": 0,
                  "reasoning_tokens": 0, "estimated_cost_usd": None,
                  "validator_errors": "", "outcome": ""}
        try:
            decision, call = ask_for_decision(prompt, previous_errors, client=client)
            record.update(call)
        except LLMUnavailable as error:
            record["outcome"] = "unavailable"
            record["validator_errors"] = str(error)
            attempts.append(record)
            return _fallback(outgoing_id, incoming_id, tracks, attempts,
                             f"LLM unavailable: {error}"), attempts
        except Exception as error:  # API error, timeout, bad JSON: all fall back
            record["outcome"] = f"api_error: {type(error).__name__}"
            record["validator_errors"] = str(error)[:300]
            attempts.append(record)
            return _fallback(outgoing_id, incoming_id, tracks, attempts,
                             f"{type(error).__name__}: {error}"), attempts

        try:
            plan = expand_decision(decision, outgoing_id, incoming_id, tracks)
            errors = validate(plan, downbeats_by_track=downbeats_by_track)
            # The rules say nothing about which audio was separated, but a plan that asks
            # for audio outside the cached stems cannot be rendered. Checked here so the
            # model gets told and can choose another cue, rather than the renderer
            # crashing later.
            errors += available_audio_errors(plan)
        except (ValueError, KeyError) as error:
            errors = [str(error)]
            plan = None

        if not errors:
            record["outcome"] = "valid"
            attempts.append(record)
            plan["llm_attempts"] = attempt
            return plan, attempts

        record["outcome"] = "retry" if attempt < max_attempts else "failed"
        record["validator_errors"] = " | ".join(errors)[:500]
        attempts.append(record)
        previous_errors = errors

    return _fallback(outgoing_id, incoming_id, tracks, attempts,
                     f"{max_attempts} attempts all failed validation"), attempts


def available_audio_errors(plan):
    """Errors for any span that is not inside a single separated stem region.

    Only the transition regions were separated (the v0 limitation), and the renderer
    reads one region at a time, so a cue whose span crosses the gap between two regions
    has no audio to read even though every musical rule is satisfied.
    """
    errors = []
    for role in ("outgoing", "incoming"):
        problem = check_span_in_one_region(plan, role)
        if problem:
            errors.append(
                problem + " Choose a cue downbeat from the allowed list instead.")
    return errors


def _fallback(outgoing_id, incoming_id, tracks, attempts, reason):
    """Build the baseline plan and mark it as a fallback, with the reason recorded."""
    plan = make_baseline_plan(outgoing_id, incoming_id, tracks)
    plan["fallback"] = True
    plan["fallback_reason"] = reason
    plan["planner"] = "baseline"
    plan["attempted_planner"] = PLANNER_NAME
    plan["llm_attempts"] = len(attempts)
    return plan

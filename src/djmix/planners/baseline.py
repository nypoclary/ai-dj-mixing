"""Rule-based baseline planner: the control condition the LLM has to beat.

It uses tempo and loudness only. Key is left as null until step 4 adds key estimation.
There is nothing clever here on purpose: it always does the same thing, so when a mix
sounds wrong it is easy to say why, and it gives the LLM something to be compared against.

What it decides:
- OUTGOING cue: the start of the last stable 16 bars of the outgoing track.
- INCOMING cue: the first stable downbeat of the incoming track.
- Time stretch: outgoing BPM / incoming BPM, applied to the incoming track only.
- Level match: both tracks measured in LUFS over the span they actually play, then the
  louder one is turned down so they meet. Gains stay inside 0..1.
- Gain envelopes: drums and "other" crossfade across the whole transition; bass swaps
  instantly at the midpoint; vocals never overlap.

"Stable" means every bar in the span is within config.STABLE_BAR_TOLERANCE of the median
bar length. This matters: t01's beat grid starts at 20.90 s and then has a 6.62 s hole at
22.8 s where bars are 1.88 s. Starting literally on the first downbeat would run the
transition straight through that hole.
"""
from pathlib import Path

import numpy as np

from djmix import config
from djmix.analyze.beats import get_beats, tempo_bpm
from djmix.audio_io import load_wav
from djmix.plan import SCHEMA_VERSION, required_span
from djmix.tempo import (bar_seconds, fold_tempo, refine_tempo_from_downbeats,
                         tempo_gap_check)

PLANNER_NAME = "baseline"


def _fit_record(fit, coarse_bpm):
    """The part of a tempo fit that is worth keeping in the plan.

    Records which window produced the tempo and how well the line fitted it, plus the
    coarse 8-beat-median tempo for comparison, so the plan shows its own working.
    """
    return {
        "window_start_s": round(fit["window_start_s"], 3),
        "window_end_s": round(fit["window_end_s"], 3),
        "n_downbeats": fit["n_downbeats"],
        "residual_std_ms": round(fit["residual_std_ms"], 2),
        "residual_max_ms": round(fit["residual_max_ms"], 2),
        "coarse_bpm_8beat_median": round(coarse_bpm, 4),
        "bpm_difference_from_coarse": round(fit["bpm"] - coarse_bpm, 4),
    }


# ---------------------------------------------------------------- stable downbeats

def find_stable_downbeat(downbeats, bars_before, bars_after, tolerance=None, prefer="last"):
    """Find a downbeat with a run of regular bars around it. Returns its index.

    bars_before / bars_after: how many bars must be regular on each side.
    prefer "first": the earliest such downbeat (used for the incoming track).
    prefer "last":  the latest such downbeat (used for the outgoing track).

    Raises ValueError when the track has no such stretch, naming what was needed.
    """
    tolerance = config.STABLE_BAR_TOLERANCE if tolerance is None else tolerance
    downbeats = np.asarray(downbeats, dtype=float)
    gaps = np.diff(downbeats)
    if len(gaps) < bars_before + bars_after:
        raise ValueError(
            f"Track has only {len(gaps)} bars, but {bars_before + bars_after} are needed."
        )
    median_bar = float(np.median(gaps))

    candidates = range(bars_before, len(downbeats) - bars_after)
    if prefer == "last":
        candidates = reversed(list(candidates))
    elif prefer != "first":
        raise ValueError(f'prefer must be "first" or "last", got {prefer!r}.')

    for index in candidates:
        window = gaps[index - bars_before:index + bars_after]
        if np.all(np.abs(window - median_bar) <= tolerance * median_bar):
            return int(index)

    raise ValueError(
        f"No downbeat has {bars_before} regular bars before it and {bars_after} after "
        f"(bars must be within {tolerance * 100:.0f}% of the {median_bar:.3f}s median). "
        "The beat grid for this track is too irregular to plan on."
    )


# ---------------------------------------------------------------- loudness

def integrated_lufs(wav_path, start_s, end_s):
    """Integrated loudness (LUFS) of one span of a track.

    LUFS follows how loud something actually sounds, which plain RMS does not: it filters
    the audio the way an ear weights frequencies and ignores quiet gaps. Two tracks at the
    same LUFS sound about equally loud.

    Measured on the full mix, not on the stems. That is an approximation, because the
    renderer plays stems through gain envelopes rather than the whole mix. It is close
    enough to remove a 14 dB difference between tracks, which is the problem being solved.
    """
    import pyloudnorm

    samples, sample_rate = load_wav(wav_path, start_s, end_s)
    meter = pyloudnorm.Meter(sample_rate)
    # pyloudnorm wants float64 and (frames, channels), which is the layout load_wav gives.
    return float(meter.integrated_loudness(samples.astype(np.float64)))


def level_gains_from_lufs(outgoing_lufs, incoming_lufs):
    """Turn two LUFS readings into two gains in 0..1 that make the tracks match.

    The QUIETER track keeps gain 1.0 and the louder one is turned down to meet it.
    Turning the quieter one up instead would need a gain above 1, which the rules forbid,
    and could clip. The whole mix is normalised to -1 dBFS at the end anyway, so working
    at the quieter level costs nothing.

    A difference of D dB becomes a linear gain of 10 ** (-D / 20).
    """
    quieter = min(outgoing_lufs, incoming_lufs)
    gains = {}
    for role, lufs in (("outgoing", outgoing_lufs), ("incoming", incoming_lufs)):
        difference_db = lufs - quieter  # 0 for the quieter track, positive for the louder
        gains[role] = float(10.0 ** (-difference_db / 20.0))
    return gains


# ---------------------------------------------------------------- gain envelopes

def baseline_envelopes(length_bars):
    """The baseline's gain envelopes. See djmix.plan for how breakpoints are read.

    A repeated bar means an instant step (the bass swap). Everything else is a
    straight-line fade.
    """
    middle = length_bars / 2.0
    return {
        "outgoing": {
            # Drums and "other" fade out across the whole transition.
            "drums": [[0, 1.0], [length_bars, 0.0]],
            "other": [[0, 1.0], [length_bars, 0.0]],
            # Bass holds, then cuts out instantly at the midpoint: never two basses.
            "bass": [[0, 1.0], [middle, 1.0], [middle, 0.0], [length_bars, 0.0]],
            # Vocals are gone by the midpoint, before the incoming vocals arrive.
            "vocals": [[0, 1.0], [middle, 0.0], [length_bars, 0.0]],
        },
        "incoming": {
            "drums": [[0, 0.0], [length_bars, 1.0]],
            "other": [[0, 0.0], [length_bars, 1.0]],
            # Bass arrives instantly at the midpoint, as the outgoing bass leaves.
            "bass": [[0, 0.0], [middle, 0.0], [middle, 1.0], [length_bars, 1.0]],
            # Vocals stay silent until the outgoing vocals have gone.
            "vocals": [[0, 0.0], [middle, 0.0], [length_bars, 1.0]],
        },
    }


# ---------------------------------------------------------------- the planner

def make_baseline_plan(outgoing_id, incoming_id, tracks, length_bars=None,
                       lead_in_bars=None, lead_out_bars=None):
    """Build a baseline transition plan for one pair. Returns the plan dict.

    tracks: {track_id: {"wav": Path, ...}} - at least the converted WAV per track.

    Raises ValueError if the tempo gap is too wide, or if either track's beat grid is
    too irregular to plan on.
    """
    length_bars = config.DEFAULT_LENGTH_BARS if length_bars is None else length_bars
    lead_in_bars = config.LEAD_IN_BARS if lead_in_bars is None else lead_in_bars
    lead_out_bars = config.LEAD_OUT_BARS if lead_out_bars is None else lead_out_bars

    if length_bars not in config.ALLOWED_LENGTHS_BARS:
        raise ValueError(
            f"length_bars {length_bars} is not allowed; "
            f"use one of {list(config.ALLOWED_LENGTHS_BARS)}."
        )

    # 1. Beats and downbeats for both tracks, plus a COARSE tempo.
    #    The coarse tempo is only used to fold into the 120-128 band and to catch a
    #    hopeless pair early. It is NOT precise enough to build a stretch ratio from:
    #    see refine_tempo_from_downbeats() in djmix.tempo for why.
    sides = {}
    for role, track_id in (("outgoing", outgoing_id), ("incoming", incoming_id)):
        wav = tracks[track_id]["wav"]
        beats, downbeats = get_beats(wav, track_id=track_id)
        coarse_bpm = float(tempo_bpm(beats, beats_per_step=1, span_steps=8))
        folded_bpm, fold_factor = fold_tempo(coarse_bpm)
        sides[role] = {
            "track_id": track_id,
            # Stored relative to the project root, so a plan reads clearly and still
            # works if the project folder moves. The renderer joins it back onto ROOT.
            "wav": Path(wav).resolve().relative_to(config.ROOT).as_posix(),
            "abs_wav": str(wav),
            "downbeats": downbeats,
            "coarse_bpm": coarse_bpm,
            "bpm": folded_bpm,
            "fold_factor": fold_factor,
        }

    # 2. Cue points, both on real downbeats with a stable run of bars around them.
    #    These come BEFORE the precise tempo, because the tempo is fitted over exactly
    #    the window each cue guarantees to be regular.
    #    Outgoing: the last place with lead-in before it and the transition after it.
    outgoing_index = find_stable_downbeat(
        sides["outgoing"]["downbeats"],
        bars_before=lead_in_bars, bars_after=length_bars, prefer="last",
    )
    #    Incoming: the first place with the transition and lead-out after it.
    incoming_index = find_stable_downbeat(
        sides["incoming"]["downbeats"],
        bars_before=0, bars_after=length_bars + lead_out_bars, prefer="first",
    )
    sides["outgoing"]["cue_s"] = float(sides["outgoing"]["downbeats"][outgoing_index])
    sides["incoming"]["cue_s"] = float(sides["incoming"]["downbeats"][incoming_index])
    sides["outgoing"]["cue_downbeat_index"] = outgoing_index
    sides["incoming"]["cue_downbeat_index"] = incoming_index

    # 3. The PRECISE tempo, fitted over the stable window around each cue.
    #    The window is the whole span find_stable_downbeat() just checked, so every bar
    #    in it is regular and the fit is trustworthy. More bars means a better slope.
    outgoing_fit = refine_tempo_from_downbeats(
        sides["outgoing"]["downbeats"],
        start_index=outgoing_index - lead_in_bars,
        bars=lead_in_bars + length_bars,
    )
    incoming_fit = refine_tempo_from_downbeats(
        sides["incoming"]["downbeats"],
        start_index=incoming_index,
        bars=length_bars + lead_out_bars,
    )
    for role, fit in (("outgoing", outgoing_fit), ("incoming", incoming_fit)):
        # The fitted tempo must still fold into the band; if the coarse tempo folded by
        # some factor, the fitted one is folded the same way so the two agree.
        sides[role]["fit"] = fit
        sides[role]["bpm"] = fit["bpm"] * sides[role]["fold_factor"]
        sides[role]["bar_seconds"] = fit["bar_seconds"] / sides[role]["fold_factor"]

    # 4. Can these two tempos be mixed at all? Checked on the PRECISE tempos.
    gap = tempo_gap_check(
        sides["outgoing"]["bpm"], sides["incoming"]["bpm"],
        outgoing_id=outgoing_id, incoming_id=incoming_id,
    )
    if not gap["ok"]:
        raise ValueError(gap["error"])

    # 4. Assemble the plan skeleton, so required_span() can measure the loudness spans.
    plan = {
        "schema_version": SCHEMA_VERSION,
        "planner": PLANNER_NAME,
        "fallback": False,
        "rationale": "",
        "pair": f"{outgoing_id}_to_{incoming_id}",
        "outgoing": {
            "track_id": outgoing_id,
            "wav": sides["outgoing"]["wav"],
            "bpm": round(sides["outgoing"]["bpm"], 4),
            "bar_seconds": round(sides["outgoing"]["bar_seconds"], 6),
            "tempo_method": outgoing_fit["method"],
            "tempo_fit": _fit_record(outgoing_fit, sides["outgoing"]["coarse_bpm"]),
            "key": None,
            "cue_s": round(sides["outgoing"]["cue_s"], 3),
            "cue_downbeat_index": outgoing_index,
            "level_gain": 1.0,
            "lufs": None,
        },
        "incoming": {
            "track_id": incoming_id,
            "wav": sides["incoming"]["wav"],
            "bpm": round(sides["incoming"]["bpm"], 4),
            "bar_seconds": round(sides["incoming"]["bar_seconds"], 6),
            "tempo_method": incoming_fit["method"],
            "tempo_fit": _fit_record(incoming_fit, sides["incoming"]["coarse_bpm"]),
            "key": None,
            "cue_s": round(sides["incoming"]["cue_s"], 3),
            "cue_downbeat_index": incoming_index,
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
        "gains": baseline_envelopes(length_bars),
    }

    # 5. Loudness, measured over exactly the span each track plays in the excerpt.
    lufs = {}
    for role in ("outgoing", "incoming"):
        start, end = required_span(plan, role)
        lufs[role] = integrated_lufs(sides[role]["abs_wav"], start, end)
    gains = level_gains_from_lufs(lufs["outgoing"], lufs["incoming"])
    for role in ("outgoing", "incoming"):
        plan[role]["lufs"] = round(lufs[role], 2)
        plan[role]["level_gain"] = round(gains[role], 4)

    # 6. A short reason, in words, for the report and for the LLM to be compared against.
    quieter = "outgoing" if lufs["outgoing"] <= lufs["incoming"] else "incoming"
    louder = "incoming" if quieter == "outgoing" else "outgoing"
    plan["rationale"] = (
        f"Baseline: {length_bars}-bar transition from the last stable bars of {outgoing_id} "
        f"({plan['outgoing']['bpm']:.2f} BPM) into the first stable bars of {incoming_id} "
        f"({plan['incoming']['bpm']:.2f} BPM). Tempo gap {gap['gap_pct']:.2f}%, so "
        f"{incoming_id} is stretched by {gap['stretch_ratio']:.4f}x. Drums and other "
        f"crossfade over all {length_bars} bars; bass swaps instantly at bar "
        f"{length_bars // 2}; {outgoing_id}'s vocals are out before {incoming_id}'s begin. "
        f"{plan[louder]['track_id']} is {abs(lufs['outgoing'] - lufs['incoming']):.1f} LU "
        f"louder, so it is turned down to {plan[louder]['level_gain']:.3f} to match."
    )
    return plan

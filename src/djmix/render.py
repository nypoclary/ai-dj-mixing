"""Deterministic renderer: turn a JSON transition plan plus stems into a WAV excerpt.

The output is laid out on the OUTGOING track's bar grid:

    | lead-in (8 bars) | transition (16 bars) | lead-out (8 bars) |
    |   outgoing only  |    both, crossfaded  |   incoming only   |
                       ^ bar 0 of the envelopes

The outgoing track plays at its own speed. The incoming track is time-stretched by one
constant ratio so its bars line up with the outgoing track's. Only the incoming track is
ever stretched (project constraint).

Everything is summed in float32, which has no clipping point, so no intermediate stage can
clip however hot it gets. One normalisation at the very end puts the peak at
config.OUTPUT_PEAK_DBFS, reusing the maths already tested in clicks.py.

Determinism: demucs runs with shifts=0 and pedalboard.time_stretch is deterministic, so
rendering the same plan twice gives byte-identical output. tests/test_render.py checks it.
"""
import json
from pathlib import Path

import numpy as np

from djmix import config
from djmix.audio_io import load_wav, save_wav
from djmix.plan import STEM_NAMES, gain_at, required_span, step_bars

RENDERER_VERSION = "1"


# ---------------------------------------------------------------- loading stems

def find_stem_region(track_id, start_s, end_s):
    """Find the cached stem folder whose region covers [start_s, end_s].

    Returns (folder, region_start_s). The region start is what turns a whole-track time
    into an offset inside the stem files, which all begin at that point.
    """
    folder_root = config.STEMS_DIR / track_id
    if not folder_root.exists():
        raise FileNotFoundError(
            f"No stems for {track_id}. Run: python scripts/separate_all.py --tracks {track_id}"
        )
    candidates = []
    for meta_file in sorted(folder_root.glob("*/meta.json")):
        meta = json.loads(meta_file.read_text())
        region = meta["region"]
        candidates.append((region["start_s"], region["end_s"], meta_file.parent))
        if region["start_s"] - 1e-6 <= start_s and end_s <= region["end_s"] + 1e-6:
            return meta_file.parent, region["start_s"]

    spans = ", ".join(f"{s:.1f}-{e:.1f}s" for s, e, _ in candidates)
    raise ValueError(
        f"{track_id} needs {start_s:.2f}-{end_s:.2f}s but no single separated region covers "
        f"it (regions: {spans}). Separate a wider region, or move the cue point."
    )


def load_stems(track_id, start_s, end_s):
    """Load the four stems for one span of one track. Returns {name: (frames, 2) array}.

    The span is given in whole-track seconds; it is converted to an offset inside the
    stem files using the region start recorded by the separator.
    """
    folder, region_start = find_stem_region(track_id, start_s, end_s)
    stems = {}
    for name in STEM_NAMES:
        audio, _ = load_wav(folder / f"{name}.wav",
                            start_s - region_start, end_s - region_start)
        stems[name] = audio
    # All four come from one separation run, so they are the same length; trim any
    # one-sample rounding difference so they can be summed.
    shortest = min(len(a) for a in stems.values())
    return {name: audio[:shortest] for name, audio in stems.items()}


# ---------------------------------------------------------------- gain envelopes

def envelope_to_samples(envelope, n_samples, bar_seconds, sample_rate, start_bar,
                        ramp_ms=None):
    """Turn a [bar, gain] envelope into a per-sample gain curve.

    start_bar: which bar position the first sample sits at. The lead-in starts at
               -lead_in_bars, so the outgoing track is already at full gain when the
               transition begins.

    Instant steps (two breakpoints on one bar) are ramped across ramp_ms instead of
    jumping, because a jump in the waveform clicks. The ramp is centred on the step, so
    the step still happens where the plan says it does.
    """
    ramp_ms = config.RAMP_MS if ramp_ms is None else ramp_ms

    bars = start_bar + np.arange(n_samples, dtype=np.float64) / sample_rate / bar_seconds
    gains = np.array([gain_at(envelope, bar) for bar in bars], dtype=np.float32)

    # Smooth each instant step with a short linear ramp.
    half = max(1, int(round(ramp_ms / 1000.0 * sample_rate / 2)))
    for step_bar in step_bars(envelope):
        centre = int(round((step_bar - start_bar) * bar_seconds * sample_rate))
        left, right = centre - half, centre + half
        if right <= 0 or left >= n_samples:
            continue  # the step falls outside this stretch of audio
        left, right = max(0, left), min(n_samples, right)
        before = gains[left] if left > 0 else gain_at(envelope, step_bar - 1e-6)
        after = gains[right - 1] if right < n_samples else gain_at(envelope, step_bar + 1e-6)
        gains[left:right] = np.linspace(before, after, right - left, dtype=np.float32)
    return gains[:, None]  # column, so it multiplies a (frames, channels) array


# ---------------------------------------------------------------- time stretch

def stretch(audio, sample_rate, ratio):
    """Time-stretch audio by a constant ratio, without changing its pitch.

    ratio > 1 plays faster and makes the audio shorter; ratio < 1 plays slower.
    ratio == 1 returns the audio untouched, so no pair with matching tempos pays the
    cost or the artefacts of a stretch that does nothing.

    high_quality comes from config (see the note there): pedalboard's default R3 engine
    was measured to stretch about 0.12% further than asked, which is 36 ms of drift over
    a 16-bar transition.
    """
    import pedalboard

    if abs(ratio - 1.0) < 1e-9:
        return audio
    stretched = pedalboard.time_stretch(
        np.ascontiguousarray(audio.T),  # pedalboard wants (channels, frames)
        sample_rate,
        stretch_factor=float(ratio),
        pitch_shift_in_semitones=0.0,
        high_quality=config.TIME_STRETCH_HIGH_QUALITY,
    )
    return np.ascontiguousarray(stretched.T).astype(np.float32)


# ---------------------------------------------------------------- the renderer

def render_plan(plan, out_path=None, sample_rate=None):
    """Render a transition plan to a WAV file. Returns a dict describing what was made."""
    sample_rate = config.SAMPLE_RATE if sample_rate is None else sample_rate
    transition = plan["transition"]
    length_bars = transition["length_bars"]
    lead_in_bars = transition["lead_in_bars"]
    lead_out_bars = transition["lead_out_bars"]
    bar_seconds = transition["bar_seconds"]  # the OUTGOING track's bar, the output grid
    ratio = plan["incoming"]["time_stretch_ratio"]

    total_bars = lead_in_bars + length_bars + lead_out_bars
    total_samples = int(round(total_bars * bar_seconds * sample_rate))
    transition_start = int(round(lead_in_bars * bar_seconds * sample_rate))

    mix = np.zeros((total_samples, config.CHANNELS), dtype=np.float32)
    parts = {}

    for role in ("outgoing", "incoming"):
        side = plan[role]
        start_s, end_s = required_span(plan, role)
        stems = load_stems(side["track_id"], start_s, end_s)

        # Where this track starts in the output, and which bar that is.
        if role == "outgoing":
            offset = 0
            start_bar = -lead_in_bars
        else:
            offset = transition_start
            start_bar = 0.0

        # Apply each stem's envelope, then sum the four stems.
        summed = None
        raw_drums = None
        for name in STEM_NAMES:
            audio = stems[name]
            if role == "incoming":
                audio = stretch(audio, sample_rate, ratio)
            if name == "drums":
                # Kept BEFORE the envelope and the level gain, for the alignment check.
                # Measuring on the finished mix does not work: the crossfade ramps
                # dominate the loudness envelope and swamp the beats themselves.
                raw_drums = audio.copy()
            # The incoming track's own bars become the outgoing track's bars after the
            # stretch, so the envelope is always read on the output grid.
            gains = envelope_to_samples(
                plan["gains"][role][name], len(audio), bar_seconds, sample_rate, start_bar
            )
            piece = audio * gains
            summed = piece if summed is None else summed + piece

        summed = summed * float(side["level_gain"])

        # Place it in the output, trimming anything past the end.
        room = total_samples - offset
        take = min(len(summed), room)
        mix[offset:offset + take] += summed[:take]
        parts[role] = {"audio": summed[:take], "offset": offset, "raw_drums": raw_drums}

    # Normalise once, at the end. Same maths as clicks.py:write_click_overlay.
    peak_before = float(np.max(np.abs(mix))) if mix.size else 0.0
    target = 10.0 ** (config.OUTPUT_PEAK_DBFS / 20.0)
    if peak_before > 0:
        normalise_gain = target / peak_before
        mix = mix * normalise_gain
    else:
        normalise_gain = 1.0

    result = {
        "renderer_version": RENDERER_VERSION,
        "pair": plan.get("pair"),
        "planner": plan.get("planner"),
        "sample_rate": sample_rate,
        "total_bars": total_bars,
        "duration_s": round(total_samples / sample_rate, 3),
        "peak_before_normalise": round(peak_before, 4),
        "normalise_gain": round(normalise_gain, 6),
        "normalise_gain_db": round(20.0 * np.log10(normalise_gain), 2) if normalise_gain > 0 else None,
        "peak_after_normalise_dbfs": round(20.0 * np.log10(float(np.max(np.abs(mix)))), 3),
        "time_stretch_ratio": ratio,
        "time_stretch_high_quality": config.TIME_STRETCH_HIGH_QUALITY,
        "out_path": None,
    }

    if out_path is not None:
        save_wav(out_path, mix, sample_rate, subtype="PCM_16")
        result["out_path"] = str(out_path)
    result["_mix"] = mix
    result["_parts"] = parts
    return result


# ---------------------------------------------------------------- alignment check

ENVELOPE_RATE = 1000  # Hz: the envelope is decimated to this before correlating


def drum_envelope(audio, sample_rate, window_ms=10.0, envelope_rate=ENVELOPE_RATE):
    """A smoothed loudness envelope of one signal, decimated to envelope_rate.

    Cross-correlating raw waveforms is dominated by whatever pitch the bass is playing.
    An amplitude envelope keeps only WHEN things hit, which is what alignment is about.

    It is decimated to 1 kHz for two reasons. It is 44 times smaller, and correlation
    costs the product of the two lengths, so the whole check runs about 2000 times
    faster. And nothing is lost: the envelope has already been smoothed over 10 ms, so
    it holds no detail finer than that, and 1 kHz still resolves 1 ms where the
    thresholds that matter are 10 ms and 25 ms.
    """
    mono = np.abs(audio).mean(axis=1) if audio.ndim > 1 else np.abs(audio)
    width = max(1, int(round(window_ms / 1000.0 * sample_rate)))
    kernel = np.ones(width, dtype=np.float64) / width
    smooth = np.convolve(mono.astype(np.float64), kernel, mode="same")
    step = max(1, int(round(sample_rate / envelope_rate)))
    return smooth[::step]


MIN_CORRELATION = 0.25  # below this the window is too sparse or too different to trust


def best_lag(outgoing_env, incoming_env, lo, hi, envelope_rate=ENVELOPE_RATE,
             max_lag_ms=120.0):
    """Find how far the incoming envelope sits from the outgoing one over [lo, hi).

    Returns (lag_ms, confidence) or (None, confidence) when there is no trustworthy peak.
    Positive lag means the incoming track is LATE.

    The window is deliberately long (half a transition, about 8 bars). A single bar is too
    short: it contains only four kicks, so a correlation peak can easily settle on the
    wrong one. Over eight bars the real alignment dominates and the wrong answers average
    out. Measured bar by bar, t01's own drums correlate against THEMSELVES at -97.9 ms on
    bar 12; over half-transition windows that does not happen.
    """
    max_lag = int(round(max_lag_ms / 1000.0 * envelope_rate))
    hi = min(hi, len(outgoing_env), len(incoming_env))
    if hi - lo < max_lag:
        return None, 0.0

    a = outgoing_env[lo:hi]
    # Pad the incoming envelope so the search can look max_lag either side of the window
    # even at the very start of the transition, where there is nothing before sample 0.
    padded = np.pad(incoming_env, (max_lag, max_lag))
    b = padded[lo:hi + 2 * max_lag]
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None, 0.0

    a = (a - a.mean()) / (np.std(a) + 1e-12)
    b = (b - b.mean()) / (np.std(b) + 1e-12)
    correlation = np.correlate(b, a, mode="valid") / len(a)
    best = int(np.argmax(correlation))
    confidence = float(correlation[best])

    if confidence < MIN_CORRELATION:
        return None, confidence
    if best == 0 or best == len(correlation) - 1:
        return None, confidence  # peak sits on the edge: the true lag is outside the search
    return (best - max_lag) / envelope_rate * 1000.0, confidence


def measure_offset_and_drift(outgoing_drums, incoming_drums, sample_rate, bar_seconds,
                             length_bars):
    """Measure the constant offset and the drift across a transition.

    Both signals must start at the first transition downbeat.

    Returns a dict with first_half_ms, second_half_ms, offset_ms, drift_ms and the two
    confidences. offset_ms is the lag in the first half; drift_ms is how much that lag
    CHANGES by the second half, which is the part a wrong stretch ratio causes.
    """
    out_env = drum_envelope(outgoing_drums, sample_rate)
    in_env = drum_envelope(incoming_drums, sample_rate)
    bar_steps = int(round(bar_seconds * ENVELOPE_RATE))  # one bar, in envelope samples
    half = length_bars // 2

    first, confidence_first = best_lag(out_env, in_env, 0, half * bar_steps)
    second, confidence_second = best_lag(
        out_env, in_env, half * bar_steps, length_bars * bar_steps)

    drift = None if (first is None or second is None) else second - first
    return {
        "first_half_ms": None if first is None else round(first, 2),
        "second_half_ms": None if second is None else round(second, 2),
        "offset_ms": None if first is None else round(first, 2),
        "drift_ms": None if drift is None else round(drift, 2),
        "confidence_first": round(confidence_first, 3),
        "confidence_second": round(confidence_second, 3),
    }


def measure_drift(outgoing_drums, incoming_drums, sample_rate, bar_seconds, length_bars,
                  max_lag_ms=120.0):
    """Measure, bar by bar, how far the incoming drums sit from the outgoing drums.

    Both signals must already be on the OUTPUT grid, with sample 0 at the start of the
    transition. Returns (lags_ms, bars_used): positive lag means the incoming track is LATE.

    A bar is DISCARDED when the correlation is too weak to trust, or when its best lag
    sits on the edge of the search window. Both mean the same thing: no real match was
    found. This is necessary, not cosmetic. Correlating t01's drums against THEMSELVES
    returns 0.0 ms for every bar except bar 12, where the drums are too sparse and the
    answer is -97.9 ms. Without this filter one such bar makes the whole measurement
    look like a 100 ms failure.

    Honest limitation even so: the two tracks have different drum patterns, so a peak can
    still line up on the wrong hit. That is why the caller compares this with the
    predicted drift and trusts neither when they disagree.
    """
    out_env = drum_envelope(outgoing_drums, sample_rate)
    in_env = drum_envelope(incoming_drums, sample_rate)
    max_lag = int(round(max_lag_ms / 1000.0 * sample_rate))
    bar_samples = int(round(bar_seconds * sample_rate))

    lags, bars_used = [], []
    for bar in range(length_bars):
        lo = bar * bar_samples
        hi = lo + bar_samples
        if hi + max_lag > min(len(out_env), len(in_env)) or lo - max_lag < 0:
            continue
        a = out_env[lo:hi]
        b = in_env[lo - max_lag:hi + max_lag]
        if np.std(a) < 1e-9 or np.std(b) < 1e-9:
            continue  # silence: nothing to align

        a = (a - a.mean()) / (np.std(a) + 1e-12)
        b = (b - b.mean()) / (np.std(b) + 1e-12)
        correlation = np.correlate(b, a, mode="valid") / len(a)  # ~ correlation coefficient
        best = int(np.argmax(correlation))

        if correlation[best] < MIN_CORRELATION:
            continue  # the two bars do not really match: no honest answer
        if best == 0 or best == len(correlation) - 1:
            continue  # peak is at the edge of the search: the true lag is outside it

        lags.append((best - max_lag) / sample_rate * 1000.0)
        bars_used.append(bar)
    return lags, bars_used


def predict_drift(plan, downbeats_by_track):
    """Predicted drift per bar, from the detected downbeats and the plan's stretch ratio.

    This asks: if the incoming track is stretched by this ratio, do its downbeats land on
    the outgoing track's? It is computed from the beat grid, not from the audio, so it is
    independent of the rendered result. Each detected downbeat carries about +/-10 ms of
    grid quantisation, so small values here are noise rather than real drift.
    """
    length_bars = plan["transition"]["length_bars"]
    ratio = plan["incoming"]["time_stretch_ratio"]
    segments = {}
    for role in ("outgoing", "incoming"):
        track_id = plan[role]["track_id"]
        index = plan[role]["cue_downbeat_index"]
        downbeats = np.asarray(downbeats_by_track[track_id], dtype=float)
        segments[role] = downbeats[index:index + length_bars + 1]
    if len(segments["outgoing"]) < 2 or len(segments["incoming"]) < 2:
        return []
    count = min(len(segments["outgoing"]), len(segments["incoming"]))
    relative_out = segments["outgoing"][:count] - segments["outgoing"][0]
    relative_in = (segments["incoming"][:count] - segments["incoming"][0]) / ratio
    return list((relative_in - relative_out) * 1000.0)


def check_alignment(plan, render_result, downbeats_by_track):
    """Compare predicted and measured drift and give a verdict. Returns a dict."""
    transition = plan["transition"]
    sample_rate = render_result["sample_rate"]
    bar_seconds = transition["bar_seconds"]
    length_bars = transition["length_bars"]
    lead_in = transition["lead_in_bars"]

    predicted = predict_drift(plan, downbeats_by_track)

    # The RAW drums of each track, both starting at the first transition downbeat.
    # Raw, because the crossfade envelopes would otherwise dominate the measurement.
    parts = render_result["_parts"]
    transition_start = int(round(lead_in * bar_seconds * sample_rate))
    outgoing = parts["outgoing"]["raw_drums"][transition_start:]
    incoming = parts["incoming"]["raw_drums"]
    measured = measure_offset_and_drift(outgoing, incoming, sample_rate, bar_seconds,
                                        length_bars)

    # Two different faults, worth separating:
    #   OFFSET is a constant head start or lag, because the two cue downbeats are not on
    #          exactly the same musical instant. Beat This writes times on a 20 ms grid,
    #          so each cue is up to 10 ms out. It does not grow.
    #   DRIFT  is the tracks pulling apart because the stretch ratio is wrong. It grows
    #          with every bar, and it is what the fitted tempo was meant to fix.
    # PREDICTED drift comes from the downbeat grid; MEASURED drift comes from the audio.
    predicted_drift = (predicted[-1] - predicted[0]) if len(predicted) >= 2 else None
    measured_offset = measured["offset_ms"]
    measured_drift = measured["drift_ms"]

    disagreement = None
    if predicted_drift is not None and measured_drift is not None:
        disagreement = abs(predicted_drift - measured_drift)

    if measured_drift is None:
        verdict = "CHECK BY EAR"
        reason = (
            "the drum patterns did not correlate well enough to measure "
            f"(confidence {measured['confidence_first']:.2f} and "
            f"{measured['confidence_second']:.2f}, need {MIN_CORRELATION}). "
            "No honest number can be given, so listen instead."
        )
    elif disagreement is not None and disagreement > config.ALIGNMENT_DISAGREE_MS:
        verdict = "CHECK BY EAR"
        reason = (
            f"predicted drift {predicted_drift:+.1f} ms and measured drift "
            f"{measured_drift:+.1f} ms differ by {disagreement:.1f} ms, more than the "
            f"{config.ALIGNMENT_DISAGREE_MS:.0f} ms limit. Cross-correlating two different "
            "drum patterns can line up on the wrong hit, so neither number is trusted."
        )
    else:
        worst = max(abs(measured["first_half_ms"]), abs(measured["second_half_ms"]))
        parts_text = (f"constant offset {measured_offset:+.1f} ms, "
                      f"drift {measured_drift:+.1f} ms across the transition")
        if worst > config.ALIGNMENT_FAIL_MS:
            verdict = "FAIL"
            reason = (f"worst misalignment {worst:.1f} ms is above the "
                      f"{config.ALIGNMENT_FAIL_MS:.0f} ms limit: heard as two separate "
                      f"hits. {parts_text}.")
        elif worst > config.ALIGNMENT_WARN_MS:
            verdict = "WARN"
            reason = (f"worst misalignment {worst:.1f} ms is above the "
                      f"{config.ALIGNMENT_WARN_MS:.0f} ms warning level: audible as a flam "
                      f"on the kick. {parts_text}.")
        else:
            verdict = "PASS"
            reason = (f"worst misalignment {worst:.1f} ms: the two kicks fuse into one "
                      f"sound. {parts_text}.")

    return {
        "pair": plan.get("pair"),
        "predicted_drift_ms": None if predicted_drift is None else round(predicted_drift, 2),
        "predicted_max_ms": round(max(abs(v) for v in predicted), 2) if predicted else None,
        "measured_offset_ms": measured_offset,
        "measured_drift_ms": measured_drift,
        "measured_first_half_ms": measured["first_half_ms"],
        "measured_second_half_ms": measured["second_half_ms"],
        "confidence_first": measured["confidence_first"],
        "confidence_second": measured["confidence_second"],
        "disagreement_ms": None if disagreement is None else round(disagreement, 2),
        "verdict": verdict,
        "reason": reason,
    }

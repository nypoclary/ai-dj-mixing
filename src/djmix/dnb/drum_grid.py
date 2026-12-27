"""A second way to find the steady grid: from the drum hits, not from the detected downbeats.

grid_repair.py trusts the beat tracker's downbeats. In a quiet breakdown the tracker gets lost
and a song with a perfectly steady tempo is refused. This module is only asked in that case.

  1. Find the tempo and beat time where the hits of the whole song line up best.
  2. Look at the song in windows of 20 s. Where the drums are clear, the hits must sit on that
     grid. A quiet window says nothing, so it counts neither for nor against the song.
  3. Keep the longest part whose clear windows are all on the grid.
  4. The beat tracker is the second opinion: its beats must agree there. Without this, music
     at another tempo could pass, because some of its hits line up with any grid.

The limits are in rules_dnb.yaml under drum_grid.
"""
import numpy as np

from djmix.dnb.grid_repair import GridRejected
from djmix.dnb.profile import PROFILE

PHASE_BINS = 200


def fit_tempo(times, strength, bpm_min, bpm_max):
    """(bpm, time of one beat) where the hits line up best."""
    best = (-1.0, 0.0, 0.0)
    for bpm in np.arange(bpm_min, bpm_max + 1e-9, 0.01):
        beat = 60.0 / bpm
        # Lay all beats on top of each other and look for the strongest moment.
        bins = (times % beat / beat * PHASE_BINS).astype(int) % PHASE_BINS
        counts = np.maximum(1, np.bincount(bins, minlength=PHASE_BINS))
        profile = np.bincount(bins, weights=strength, minlength=PHASE_BINS) / counts
        smooth = np.convolve(np.r_[profile[-2:], profile, profile[:2]], np.ones(5) / 5, "valid")
        i = int(np.argmax(smooth))
        if smooth[i] > best[0]:
            best = (smooth[i], bpm, (i + 0.5) / PHASE_BINS * beat)
    return float(best[1]), float(best[2])


def measure_windows(times, strength, beats, beat, window_s):
    """[(start, end, offset in seconds, clearness)] for windows that overlap by half."""
    lags, found = np.arange(-beat / 2, beat / 2, 0.002), []
    for begin in np.arange(0.0, times[-1] - window_s / 2, window_s / 2):
        end = min(begin + window_s, times[-1])
        inside = beats[(beats >= begin) & (beats < end)]
        scores = np.array([np.interp(inside + lag, times, strength).mean() for lag in lags])
        clearness = scores.max() / max(scores.mean(), 1e-9)
        found.append((begin, end, float(lags[int(np.argmax(scores))]), float(clearness)))
    return found


def longest_part(windows, limits, bar):
    """The clear windows of the longest part that stays on the grid."""
    allowed = limits["max_offset_ms"] / 1000.0
    parts, part = [], []
    for window in windows:
        begin, _, offset, clearness = window
        if clearness < limits["min_clearness"]:
            continue
        if part and begin - part[-1][1] > limits["max_quiet_bars"] * bar:
            parts, part = [*parts, part], []
        if abs(offset) <= allowed:
            part.append(window)
        else:
            parts, part = [*parts, part], []
    return max([*parts, part], key=lambda p: p[-1][1] - p[0][0] if p else 0.0)


def on_grid(times, start, beat, tolerance):
    return np.abs((times - start + beat / 2) % beat - beat / 2) <= tolerance


def drum_grid(tracker_beats, downbeats, duration_s, times, strength, profile=None):
    """The same result as grid_repair.repair_grid(). Raises GridRejected."""
    profile = PROFILE if profile is None else profile
    limits, rules = profile["drum_grid"], profile["rules"]
    tolerance = profile["grid_repair"]["match_tolerance_ms"] / 1000.0
    tracker_beats, downbeats = np.asarray(tracker_beats, float), np.asarray(downbeats, float)

    bpm, start = fit_tempo(times, strength, rules["bpm_min"] - rules["bpm_band_tolerance"],
                           rules["bpm_max"] + rules["bpm_band_tolerance"])
    beat = 60.0 / bpm
    grid = np.arange(start, duration_s, beat)
    windows = measure_windows(times, strength, grid, beat, limits["window_s"])
    part = longest_part(windows, limits, 4 * beat)
    if not part:
        raise GridRejected("The drum hits do not stay on one beat between "
                           f"{rules['bpm_min']:.0f} and {rules['bpm_max']:.0f} BPM.")

    # The last few seconds at each end of the song are too short for a window of their own.
    begin, end = part[0][0], part[-1][1]
    if duration_s - end <= limits["window_s"] / 2:
        end = duration_s

    heard = np.array([b for b in tracker_beats if any(w[0] <= b < w[1] for w in part)])
    agree = float(np.mean(on_grid(heard, start, beat, tolerance))) if len(heard) else 0.0
    bars = (end - begin) / (4 * beat)
    problems = []
    if agree < limits["min_tracker_agreement"]:
        problems.append(f"the beat tracker agrees with only {agree:.0%} of it "
                        f"(needs {limits['min_tracker_agreement']:.0%})")
    if bars < limits["min_bars"]:
        problems.append(f"it is only {bars:.0f} bars long (needs {limits['min_bars']})")
    if problems:
        raise GridRejected(f"The longest steady part at {bpm:.1f} BPM is no use: "
                           + "; ".join(problems) + ".")

    # Which of the four beats does the tracker call beat 1? Move the start onto that one.
    votes = downbeats[(downbeats >= begin) & (downbeats < end)]
    votes = votes[on_grid(votes, start, beat, tolerance)]
    if len(votes):
        numbers = np.round((votes - start) / beat).astype(int) % 4
        start += int(np.argmax(np.bincount(numbers, minlength=4))) * beat

    first = int(np.ceil((begin - start) / beat - 1e-9))
    last = int(np.floor((end - start) / beat))
    beats = start + np.arange(first, last + 1) * beat
    offsets = [1000 * w[2] for w in part]
    report = {
        "method": "drum_hits",
        "bpm": round(bpm, 3),
        "detected_downbeats": int(len(downbeats)),
        "fit_fraction": round(agree, 3),
        "usable_fraction": round(min(1.0, (end - begin) / duration_s), 3),
        "usable_s": [round(float(beats[0]), 2), round(float(beats[-1]), 2)],
        "did_not_fit": int(len(downbeats) - len(votes)),
        "duplicates_or_strays_removed": int(len(downbeats) - len(votes)),
        "bars_filled_in": int(max(0, round(bars) - len(votes))),
        "clear_windows": len(part),
        "quiet_windows": len([w for w in windows if begin <= w[0] and w[1] <= end + 1e-6
                              and w[3] < limits["min_clearness"]]),
        "audio_drift_ms": round(max(offsets) - min(offsets), 1),
        "audio_offsets_ms": [round(o) for o in offsets],
        "limits": dict(limits),
    }
    return {"bpm": bpm, "bar_seconds": 4 * beat, "beats": beats,
            "first_beat_position": first % 4, "report": report}

"""Grid repair: turn a broken downbeat list into one steady grid, or reject the track.

Beat This keeps switching between counting D&B at 87 and at 174 BPM, skips downbeats and
sometimes writes one downbeat twice. But D&B is made at one constant tempo, so the true grid
needs only two numbers: the tempo, and the time of one beat.

  1. Search for the tempo and start time that the most detected downbeats agree with.
  2. Sharpen both with a straight-line fit through the downbeats that agree.
  3. Write out every beat from those two numbers. Duplicates vanish and gaps are filled,
     because the detected list is no longer used.
  4. If the whole song misses the limits in rules_dnb.yaml, keep only its longest steady part.
  5. Reject the track if that part misses the limits too, or is too short.

The grid says where BEATS are. Which beat is beat 1 is decided in beat_one.py.
"""
import numpy as np

from djmix.dnb.profile import PROFILE


class GridRejected(ValueError):
    """The track does not fit one steady grid within the limits."""


def fit_steady_grid(downbeats, bpm_min, bpm_max, tolerance_s):
    """Find (bpm, start_s) that the most downbeats fit. start_s is on a downbeat."""
    downbeats = np.asarray(downbeats, dtype=float)
    if len(downbeats) < 8:
        raise GridRejected(f"Only {len(downbeats)} downbeats were detected; 8 are needed.")

    best = (-1, 0.0, 0.0, 0.0)
    for bpm in np.arange(bpm_min, bpm_max + 1e-9, 0.01):
        bar = 240.0 / bpm
        phases = np.sort(downbeats % bar)
        # The best start time is where the most phases fall in one window. The list is
        # repeated one bar later so that a group sitting across the bar line stays whole.
        wrapped = np.concatenate([phases, phases + bar])
        ends = np.searchsorted(wrapped, phases + 2 * tolerance_s, side="right")
        counts = ends - np.arange(len(phases))
        i = int(np.argmax(counts))
        group = wrapped[i:ends[i]]
        # Between equal counts, prefer the tightest group.
        key = (int(counts[i]), -float(np.std(group)))
        if key > best[:2]:
            best = (key[0], key[1], bpm, float(np.mean(group)) % bar)

    bpm, start = best[2], best[3]
    for _ in range(3):  # line fit through the agreeing downbeats; its slope is the bar
        bar = 240.0 / bpm
        steps = np.round((downbeats - start) / bar)
        fits = np.abs(downbeats - start - steps * bar) <= tolerance_s
        slope, start = np.polyfit(steps[fits], downbeats[fits], 1)
        bpm = 240.0 / slope
    return float(bpm), float(start)


def audio_drift_ms(onset_times, onset_strength, beats, window_s=20.0, search_ms=50.0):
    """How far the audio's hits move against the grid, in ms (max minus min over windows)."""
    lags = np.arange(-search_ms, search_ms + 1, 2.0) / 1000.0
    offsets = []
    for begin in np.arange(beats[0], beats[-1] - window_s, window_s / 2):
        inside = beats[(beats >= begin) & (beats < begin + window_s)]
        scores = [np.interp(inside + lag, onset_times, onset_strength).mean() for lag in lags]
        if np.max(scores) > 1.15 * np.mean(scores):  # skip windows with no clear hits
            offsets.append(1000.0 * lags[int(np.argmax(scores))])
    if len(offsets) < 3:
        return None, offsets
    return float(np.max(offsets) - np.min(offsets)), offsets


def longest_steady_part(steps, fits, max_gap):
    """(first bar, last bar) of the longest part without a long unsupported stretch."""
    supported = np.unique(steps[fits])
    parts = np.split(supported, np.flatnonzero(np.diff(supported) > max_gap) + 1)
    best = max(parts, key=lambda part: part[-1] - part[0])
    return best[0], best[-1]


def repair_grid(downbeats, duration_s, onset_times=None, onset_strength=None, profile=None,
                keep_whole=False):
    """Return the repaired grid and its evidence. Raises GridRejected when it does not fit.

    Result keys: bpm, bar_seconds, beats (every beat), first_beat_position (which of 0-3
    the tracker thinks beats[0] is), and "report" with the numbers behind the decision.

    keep_whole: a person has marked a phrase start, so the grid of the steady part is carried
    on through the whole song instead of cut. The steady part must still pass every limit.
    """
    profile = PROFILE if profile is None else profile
    limits, rules = profile["grid_repair"], profile["rules"]
    tolerance = limits["match_tolerance_ms"] / 1000.0
    downbeats = np.asarray(downbeats, dtype=float)
    low = rules["bpm_min"] - rules["bpm_band_tolerance"]
    high = rules["bpm_max"] + rules["bpm_band_tolerance"]

    bpm, start = fit_steady_grid(downbeats, low, high, tolerance)
    bar = 240.0 / bpm
    beat = bar / 4.0

    steps = np.round((downbeats - start) / bar)
    fits = np.abs(downbeats - start - steps * bar) <= tolerance
    fraction = float(np.mean(fits))
    supported = np.unique(steps[fits])
    edges = np.concatenate([[np.floor((downbeats[0] - start) / bar)], supported,
                            [np.ceil((downbeats[-1] - start) / bar)]])
    longest_gap = int(np.max(np.diff(edges)))
    n_grid_bars = int(np.ceil((downbeats[-1] - start) / bar)
                      - np.floor((downbeats[0] - start) / bar))

    first = int(np.ceil(-start / beat - 1e-9))
    last = int(np.floor((duration_s - start) / beat))

    # The whole song misses a limit: judge its longest steady part by the same limits.
    whole_fraction, usable = fraction, 1.0
    if fraction < limits["min_fit_fraction"] or longest_gap > limits["max_unsupported_bars"]:
        a, b = longest_steady_part(steps, fits, limits["max_unsupported_bars"])
        inside = (steps >= a) & (steps <= b)
        part = float(np.mean(fits[inside]))
        # A side is only cut where the support stopped, not at the song's own start or end.
        cut_start = a - steps[0] > limits["max_unsupported_bars"]
        cut_end = steps[-1] - b > limits["max_unsupported_bars"]
        part_first = int(a) * 4 if cut_start else first
        part_last = int(b) * 4 if cut_end else last
        share = (part_last - part_first) / (last - first)
        if part >= limits["min_fit_fraction"] and share >= limits["min_usable_fraction"]:
            fraction = part
            if not keep_whole:
                first, last, usable = part_first, part_last, share
            supported = supported[(supported >= a) & (supported <= b)]
            longest_gap = int(np.max(np.diff(supported)))
            n_grid_bars = int(b - a)
    beats = start + np.arange(first, last + 1) * beat

    drift, offsets = None, []
    if onset_times is not None:
        drift, offsets = audio_drift_ms(onset_times, onset_strength, beats)

    report = {
        "bpm": round(bpm, 3),
        "detected_downbeats": int(len(downbeats)),
        # For the part of the song that the grid is used for.
        "fit_fraction": round(whole_fraction if keep_whole else fraction, 3),
        "steady_part_fit_fraction": round(fraction, 3),
        "whole_song_fit_fraction": round(whole_fraction, 3),
        "usable_fraction": round(usable, 3),
        "usable_s": [round(float(beats[0]), 2), round(float(beats[-1]), 2)],
        "did_not_fit": int(np.sum(~fits)),
        "duplicates_or_strays_removed": int(len(downbeats) - len(supported)),
        "bars_filled_in": int(max(0, n_grid_bars - len(supported))),
        "longest_unsupported_bars": longest_gap,
        "audio_drift_ms": None if drift is None else round(drift, 1),
        "audio_offsets_ms": [round(o) for o in offsets],
        "limits": dict(limits),
    }
    problems = []
    if not low <= bpm <= high:
        problems.append(f"tempo {bpm:.2f} BPM is outside {low}-{high}")
    if fraction < limits["min_fit_fraction"]:
        problems.append(f"only {fraction:.0%} of downbeats fit one grid "
                        f"(needs {limits['min_fit_fraction']:.0%})")
    if longest_gap > limits["max_unsupported_bars"]:
        problems.append(f"{longest_gap} bars in a row have no supporting downbeat "
                        f"(at most {limits['max_unsupported_bars']})")
    if onset_times is not None and drift is None:
        problems.append("too few clear hits to check that the tempo is steady")
    if drift is not None and drift > limits["max_audio_drift_ms"]:
        problems.append(f"the audio moves {drift:.0f} ms against the grid "
                        f"(at most {limits['max_audio_drift_ms']:.0f} ms)")
    if problems:
        raise GridRejected("Track rejected: " + "; ".join(problems) + ".")

    return {"bpm": bpm, "bar_seconds": bar, "beats": beats,
            "first_beat_position": first % 4, "report": report}


def downbeats_from_beats(beats, first_beat_position, shift=0):
    """Every beat 1, given which position beats[0] holds and a shift of 0-3 beats later."""
    first_one = (shift - first_beat_position) % 4
    return np.asarray(beats)[first_one::4]

"""Decide which beat of the repaired grid is beat 1, by scoring all 4 possibilities.

Evidence, each scored 0 to 1 for every position:
  kick      The basic D&B "two-step" bar has kicks on the 1st and 11th sixteenth note.
  snare     Its snares are on beats 2 and 4. This alone cannot tell beat 1 from beat 3.
  sections  Drops and other big level changes start on beat 1 of a bar.

Kick and snare are read from the drums stem, only in bars where the drums are loud. A track
that is not two-step (half-time, for example) breaks the pattern assumption, so its scores
come out low and close together, and the confidence says so.
"""
import librosa
import numpy as np

from djmix.dnb.profile import PROFILE

KICK_STEPS = (0, 10)   # 16th notes, counted from beat 1
SNARE_STEPS = (4, 12)
HOP = 128
N_SECTION_CHANGES = 12


def band_onsets(audio, sample_rate, low_hz, high_hz):
    """Onset strength (how suddenly the level rises) in one frequency band."""
    spectrum = np.abs(librosa.stft(audio, n_fft=1024, hop_length=HOP))
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=1024)
    level = np.log1p(10 * spectrum[(freqs >= low_hz) & (freqs < high_hz)])
    return np.maximum(0, np.diff(level, axis=1, prepend=level[:, :1])).mean(axis=0)


def sixteenth_table(onsets, sample_rate, beats):
    """Strongest onset near every 16th note. Returns an array (n_beats, 4)."""
    beat = float(np.median(np.diff(beats)))
    table = np.zeros((len(beats), 4))
    for step in range(4):
        times = beats + step * beat / 4
        first = np.maximum(0, ((times - 0.02) * sample_rate / HOP).astype(int))
        last = ((times + 0.04) * sample_rate / HOP).astype(int)
        for i, (a, b) in enumerate(zip(first, last)):
            table[i, step] = onsets[a:b].max(initial=0.0)
    return table


def level_per_beat(audio, sample_rate, beats):
    """RMS level in dB of each beat, with a floor at -80 dB."""
    edges = (np.append(beats, 2 * beats[-1] - beats[-2]) * sample_rate).astype(int)
    edges = np.clip(edges, 0, len(audio))
    levels = [np.sqrt(np.mean(audio[a:b] ** 2)) if b > a else 0.0
              for a, b in zip(edges[:-1], edges[1:])]
    return 20 * np.log10(np.maximum(levels, 1e-4))


def section_changes(levels, count=N_SECTION_CHANGES, span=16):
    """The biggest level changes. Returns [(beat index, change in dB)], strongest first.

    The change at beat i compares the 16 beats from i with the 16 beats before it. Each
    change blocks its neighbours, so one drop is counted once.
    """
    change = np.zeros(len(levels))
    for i in range(span, len(levels) - span):
        change[i] = levels[i:i + span].mean() - levels[i - span:i].mean()
    size, picked = np.abs(change), []
    while len(picked) < count and size.max() > 3.0:
        i = int(np.argmax(size))
        picked.append((i, float(change[i])))
        size[max(0, i - span):i + span + 1] = 0.0
    return picked


def pattern_score(profile, steps):
    """How well a 16-step profile matches hits on `steps`: a correlation, 0 to 1."""
    template = np.zeros(16)
    template[list(steps)] = 1.0
    if np.std(profile) < 1e-9:
        return 0.0
    return float(max(0.0, np.corrcoef(profile, template)[0, 1]))


def score_positions(drums, bass, sample_rate, beats, profile=None):
    """Score the 4 positions. Returns a dict with the winner, runner-up and all evidence.

    Position p means "beats[p], beats[p+4], ... are beat 1".
    """
    settings = (PROFILE if profile is None else profile)["beat_one"]
    kick = sixteenth_table(band_onsets(drums, sample_rate, 40, 120), sample_rate, beats)
    body = sixteenth_table(band_onsets(drums, sample_rate, 150, 300), sample_rate, beats)
    kick = kick / (np.percentile(kick, 95) + 1e-9)
    # A kick also leaks into the snare band, so the kick is subtracted from it.
    snare = body / (np.percentile(body, 95) + 1e-9) - kick

    drum_levels = level_per_beat(drums, sample_rate, beats)
    loud = np.percentile(drum_levels, 95) - 6.0
    levels = np.maximum(drum_levels, -50) + np.maximum(
        level_per_beat(bass, sample_rate, beats), -50)
    changes = section_changes(levels / 2)
    total_change = sum(abs(c) for _, c in changes)

    rows = []
    for position in range(4):
        starts = [i for i in range(position, len(beats) - 3, 4)
                  if drum_levels[i:i + 4].mean() > loud]
        kick_profile = np.mean([kick[i:i + 4].ravel() for i in starts], axis=0)
        snare_profile = np.mean([snare[i:i + 4].ravel() for i in starts], axis=0)
        here = sum(abs(c) for i, c in changes if i % 4 == position)
        row = {
            "position": position,
            "kick": round(pattern_score(kick_profile, KICK_STEPS), 3),
            "snare": round(pattern_score(snare_profile, SNARE_STEPS), 3),
            "sections": round(here / total_change if total_change else 0.0, 3),
            "loud_bars_used": len(starts),
        }
        row["score"] = round(sum(settings["weights"][k] * row[k]
                                 for k in ("kick", "snare", "sections")), 3)
        rows.append(row)

    ranked = sorted(rows, key=lambda r: -r["score"])
    gap = ranked[0]["score"] - ranked[1]["score"]
    confidence = ("high" if gap >= settings["high_confidence_gap"]
                  else "medium" if gap >= settings["medium_confidence_gap"] else "low")
    return {
        "best": ranked[0]["position"],
        "runner_up": ranked[1]["position"],
        "gap": round(gap, 3),
        "confidence": confidence,
        "positions": rows,
        "section_changes": [{"beat": i, "time_s": round(float(beats[i]), 2),
                             "change_db": round(c, 1), "position": i % 4}
                            for i, c in sorted(changes)],
    }


def phrase_origin(changes, best_position, phrase_bars=16):
    """Which bar (0 to phrase_bars-1) phrases start on, from the big section changes.

    Returns (origin, share of the total change that falls on those lines).
    """
    votes = np.zeros(phrase_bars)
    for change in changes:
        if change["position"] == best_position:
            bar = (change["beat"] - best_position) // 4
            votes[bar % phrase_bars] += abs(change["change_db"])
    total = sum(abs(c["change_db"]) for c in changes)
    if total == 0:
        return 0, 0.0
    origin = int(np.argmax(votes))
    return origin, round(float(votes[origin] / total), 3)


def kick_offset_s(drums, sample_rate, downbeats, window_ms=40.0):
    """Median time from the grid's beat 1 to the kick's attack, over loud bars.

    Beat This is up to 10 ms off per track. Measuring both tracks against their own kicks,
    in the same way, is what lets the two sets of kicks land together.
    """
    spectrum = np.fft.rfft(drums)
    freqs = np.fft.rfftfreq(len(drums), 1 / sample_rate)
    spectrum[freqs > 150] = 0
    low = np.abs(np.fft.irfft(spectrum, len(drums)))
    width = int(0.004 * sample_rate)
    low = np.convolve(low, np.ones(width) / width, mode="same")
    half = int(window_ms / 1000 * sample_rate)
    centres = (np.asarray(downbeats) * sample_rate).astype(int)
    windows = [(low[c - half:c + half]) for c in centres
               if c - half >= 0 and c + half <= len(low)]
    peaks = np.array([w.max() for w in windows])
    offsets = [np.argmax(w >= 0.5 * p) - half
               for w, p in zip(windows, peaks) if p > 0.5 * np.percentile(peaks, 95)]
    if len(offsets) < 8:
        return 0.0, None, len(offsets)
    offsets = np.array(offsets) / sample_rate
    spread = float(np.percentile(offsets, 75) - np.percentile(offsets, 25))
    return float(np.median(offsets)), spread, len(offsets)

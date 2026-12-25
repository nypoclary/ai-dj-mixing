"""Per-bar features: energy, vocal activity and bass activity.

Everything here works on a BAR GRID: a list of downbeat times. One number comes out per
bar, so a feature summary can be read as "bar 12 is loud and has vocals" rather than as
thousands of samples. That is the form the LLM planner needs in step 6.

All three measures are RMS in dBFS:
    rms   = sqrt(mean(sample^2))     how much energy is in the bar
    dBFS  = 20 * log10(rms)          the same thing on a decibel scale, where 0 is
                                     full scale and quieter sounds are negative

Decibels are used because loudness is multiplicative: a bar at -20 dBFS and one at
-40 dBFS differ by a factor of 10 in amplitude, which a linear number hides.

Activity (vocals, bass) is just that level compared with a threshold from config. It is
deliberately blunt. A stem is "active" in a bar if it is loud enough to be heard, which
is all the no-vocal-overlap rule needs to know.
"""
import numpy as np

from djmix import config

SILENCE_DBFS = -120.0  # what to report for a bar holding digital silence


def rms_dbfs(samples):
    """Root-mean-square level of some samples, in dBFS. Silence gives SILENCE_DBFS."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size == 0:
        return SILENCE_DBFS
    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms <= 0:
        return SILENCE_DBFS
    return float(20.0 * np.log10(rms))


def bar_spans(downbeats, start_s=None, end_s=None):
    """Turn a downbeat list into (bar_index, start_s, end_s) for each complete bar.

    Only bars that lie fully inside [start_s, end_s] are returned, so a feature summary
    never claims to describe audio that was not analysed. bar_index counts from the first
    downbeat given, not from the first bar returned, so indices still line up with the
    track's own downbeat list.
    """
    downbeats = np.asarray(downbeats, dtype=float)
    spans = []
    for index in range(len(downbeats) - 1):
        bar_start, bar_end = float(downbeats[index]), float(downbeats[index + 1])
        if start_s is not None and bar_start < start_s - 1e-6:
            continue
        if end_s is not None and bar_end > end_s + 1e-6:
            continue
        spans.append((index, bar_start, bar_end))
    return spans


def levels_per_bar(audio, sample_rate, spans, audio_start_s=0.0):
    """RMS level in dBFS for each bar span.

    audio_start_s: the time the first sample of `audio` corresponds to. Stem files begin
    partway into a track, so without this every bar would be read from the wrong place.
    """
    audio = np.asarray(audio)
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    levels = []
    for _, bar_start, bar_end in spans:
        first = int(round((bar_start - audio_start_s) * sample_rate))
        last = int(round((bar_end - audio_start_s) * sample_rate))
        first, last = max(0, first), min(len(mono), last)
        levels.append(rms_dbfs(mono[first:last]) if last > first else SILENCE_DBFS)
    return levels


def activity_from_levels(levels, threshold_dbfs):
    """Turn per-bar levels into True/False: is this stem loud enough to be heard?"""
    return [bool(level > threshold_dbfs) for level in levels]


def vocal_activity(levels):
    """Which bars have audible vocals, using the threshold in config."""
    return activity_from_levels(levels, config.VOCAL_ACTIVE_DBFS)


def bass_activity(levels):
    """Which bars have an audible bassline, using the threshold in config."""
    return activity_from_levels(levels, config.BASS_ACTIVE_DBFS)


def active_spans(spans, flags):
    """Group consecutive active bars into (start_s, end_s) runs, for reporting.

    Useful as a sanity check: t04's vocal hook should come out as roughly 62-115 s.
    """
    runs = []
    current = None
    for (_, bar_start, bar_end), active in zip(spans, flags):
        if active and current is None:
            current = [bar_start, bar_end]
        elif active:
            current[1] = bar_end
        elif current is not None:
            runs.append((round(current[0], 2), round(current[1], 2)))
            current = None
    if current is not None:
        runs.append((round(current[0], 2), round(current[1], 2)))
    return runs

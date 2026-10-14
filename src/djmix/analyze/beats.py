"""Beat and downbeat tracking with one entry point: get_beats().

Backends (chosen with config.BEAT_BACKEND, fallback order: Beat This, then librosa):
- "beat_this": Beat This neural network (default). Finds beats and downbeats.
- "librosa":   librosa.beat.beat_track finds beats. Downbeats are estimated by
               grouping beats in fours (4/4) and choosing the offset with the
               most low-frequency (kick/bass) energy.

The rest of the project only calls get_beats() and never needs to know which
backend was used. Input must be a converted WAV (scripts/convert_to_wav.py).

Results are cached as JSON in data/cache/features/<track_id>/. The cache file name
contains everything that changes the result: backend, model, wrapper version and
a hash of the WAV file's bytes.

qa_beats() runs automatic sanity checks on a result (tempo, 4-beat bars, steadiness).
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from djmix import config

BEATS_PER_BAR = 4  # project constraint: 4/4 house/EDM
WRAPPER_VERSION = "2"  # bump when the output of get_beats() changes, to invalidate old caches
LIBROSA_MODEL = "beat_track"  # model name used for the librosa backend in cache names and reports


def get_beats(audio_path, track_id=None, backend=None, model=None, force=False):
    """Return (beats, downbeats): two numpy arrays of times in seconds.

    audio_path: a converted .wav file (see scripts/convert_to_wav.py).
    track_id:   name of the cache folder. None means the file name without extension.
    backend:    "beat_this" or "librosa". None means config.BEAT_BACKEND.
    model:      Beat This model, e.g. "final0". None means config.BEAT_THIS_CHECKPOINT.
                Ignored for librosa.
    force:      True recomputes even if a cached result exists.
    """
    require_wav(audio_path)
    backend = backend or config.BEAT_BACKEND
    model = model_name(backend, model)
    cache_file = cache_path(audio_path, track_id, backend, model)

    # 1. Use the cached result if there is one.
    if cache_file.exists() and not force:
        data = json.loads(cache_file.read_text())
        return np.array(data["beats"]), np.array(data["downbeats"])

    # 2. Otherwise run the chosen backend.
    if backend == "beat_this":
        beats, downbeats = _beats_with_beat_this(audio_path, model)
    elif backend == "librosa":
        beats, downbeats = _beats_with_librosa(audio_path)
    else:
        raise ValueError(f'Unknown beat backend "{backend}". Use "beat_this" or "librosa".')

    # 3. Save to the cache as JSON.
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "audio_path": str(audio_path),
        "backend": backend,
        "model": model,
        "wrapper_version": WRAPPER_VERSION,
        "beats": beats.tolist(),
        "downbeats": downbeats.tolist(),
    }
    cache_file.write_text(json.dumps(data, indent=2))
    return beats, downbeats


def require_wav(audio_path):
    """Raise a clear error unless the file is a .wav (the pipeline only reads converted WAVs)."""
    if Path(audio_path).suffix.lower() != ".wav":
        raise ValueError(
            f'"{audio_path}" is not a .wav file. The pipeline only reads converted WAVs. '
            "Convert first with: python scripts/convert_to_wav.py "
            "(writes 44.1 kHz stereo WAVs to data/tracks_wav/)."
        )


def model_name(backend, model=None):
    """Return the model name for a backend: the Beat This checkpoint, or LIBROSA_MODEL."""
    if backend == "librosa":
        return LIBROSA_MODEL
    return model or config.BEAT_THIS_CHECKPOINT


def cache_path(audio_path, track_id=None, backend=None, model=None):
    """Return the JSON cache file for this audio content, backend, model and wrapper version."""
    backend = backend or config.BEAT_BACKEND
    model = model_name(backend, model)
    track_id = track_id or Path(audio_path).stem
    content_hash = file_sha1(audio_path)[:12]
    name = f"beats_{backend}_{model}_v{WRAPPER_VERSION}_{content_hash}.json"
    return config.FEATURES_DIR / track_id / name


def file_sha1(path):
    """Return the sha1 hash (hex) of a file's bytes, read in 1 MB chunks."""
    sha1 = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha1.update(chunk)
    return sha1.hexdigest()


def _beats_with_beat_this(audio_path, model):
    """Run the Beat This model. Uses the GPU (cuda) if there is one, otherwise the CPU."""
    # Imported here so the librosa backend works without loading torch.
    import torch
    from beat_this.inference import File2Beats

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # dbn=False: the DBN post-processing option needs madmom, which we do not use.
    file2beats = File2Beats(checkpoint_path=model, device=device, dbn=False)
    beats, downbeats = file2beats(str(audio_path))
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def _beats_with_librosa(audio_path):
    """Beats from librosa.beat.beat_track, downbeats from low-frequency energy."""
    import librosa

    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    _, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beats = librosa.frames_to_time(beat_frames, sr=sr)
    downbeats = estimate_downbeats(y, sr, beats)
    return beats, downbeats


def estimate_downbeats(y, sr, beats):
    """Choose every 4th beat, starting at the offset (0-3) with the most kick/bass energy.

    In house music the strongest low-frequency hit (kick plus bass note) usually
    lands on beat 1 of the bar, so that offset is taken as the downbeat.
    """
    if len(beats) < BEATS_PER_BAR:
        return beats[:1]
    energy = low_frequency_energy_at(y, sr, beats)
    scores = [energy[offset::BEATS_PER_BAR].mean() for offset in range(BEATS_PER_BAR)]
    best_offset = int(np.argmax(scores))
    return beats[best_offset::BEATS_PER_BAR]


def low_frequency_energy_at(y, sr, times, max_freq=150.0):
    """Return the energy below max_freq Hz at each time in `times` (seconds)."""
    import librosa

    hop = 512
    spectrum = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low_energy = spectrum[freqs <= max_freq].sum(axis=0)  # one value per frame
    frames = librosa.time_to_frames(times, sr=sr, hop_length=hop)
    frames = np.clip(frames, 0, len(low_energy) - 1)
    return low_energy[frames]


# ---------------------------------------------------------------------------
# Automatic QA
# ---------------------------------------------------------------------------

QA_BPM_AGREE_PCT = 2.0  # beats tempo vs bars tempo must agree within this
QA_MIN_FOUR_BEAT_FRACTION = 0.95  # at least this fraction of bars must have exactly 4 beats
QA_MAX_GUESS_DIFF_PCT = 3.0  # tempo must be within this of bpm_guess
QA_HALF_DOUBLE_PCT = 3.0  # "within 3% of 2x or 0.5x bpm_guess" counts as half/double
QA_TEMPO_SPAN_BEATS = 8  # measure tempo over 8 beats (2 bars), not single intervals


def tempo_bpm(times, beats_per_step, span_steps):
    """Tempo in BPM from the median duration of `span_steps` consecutive steps.

    Why not 60 / median(single intervals)? Beat This outputs times on a 20 ms grid
    (50 frames per second), librosa on a ~23 ms grid. At 128 BPM one beat is 23.4
    frames, so single intervals are stored as 23 or 24 frames, and their median
    (23 frames = 0.46 s) reads as 130.4 BPM: 1.9% too fast. Measuring across
    8 beats divides that rounding error by 8.

    times:          beat or downbeat times in seconds
    beats_per_step: 1 for beats, 4 for downbeats (one bar = 4 beats)
    span_steps:     how many steps to measure across (e.g. 8 beats or 2 bars)
    """
    span = min(span_steps, len(times) - 1)
    span_durations = times[span:] - times[:-span]
    return 60.0 * beats_per_step * span / np.median(span_durations)


def qa_beats(beats, downbeats, bpm_guess=None):
    """Run automatic checks on a beat tracking result. Returns a dict.

    Tempo is measured over 8 beats (see tempo_bpm), not 60 / median(single interval).

    Keys: bpm_from_beats, bpm_from_bars, bpm_agree, beats_vs_bars_pct,
    beats_per_bar_histogram, fraction_4beat_bars, downbeat_interval_cv,
    bpm_vs_guess_pct, half_double_flag, verdict ("PASS" or "REVIEW"), reasons.
    """
    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)
    if len(beats) < 2 or len(downbeats) < 2:
        return {"verdict": "REVIEW", "reasons": ["fewer than 2 beats or 2 downbeats"]}

    # Tempo two ways: from beat spacing, and from bar spacing (4 beats per bar),
    # both measured over 8 beats (see tempo_bpm for why not single intervals).
    beat_interval = np.median(np.diff(beats))
    bar_intervals = np.diff(downbeats)
    bpm_from_beats = tempo_bpm(beats, beats_per_step=1, span_steps=QA_TEMPO_SPAN_BEATS)
    bpm_from_bars = tempo_bpm(downbeats, beats_per_step=BEATS_PER_BAR, span_steps=QA_TEMPO_SPAN_BEATS // BEATS_PER_BAR)
    beats_vs_bars_pct = 100.0 * abs(bpm_from_beats - bpm_from_bars) / bpm_from_beats
    bpm_agree = bool(beats_vs_bars_pct < QA_BPM_AGREE_PCT)

    # How many beats fall in each bar (from one downbeat up to the next)?
    # A small tolerance stops a beat sitting a few ms before a downbeat from counting twice.
    tolerance = 0.25 * beat_interval
    histogram = {"3": 0, "4": 0, "5": 0, "other": 0}
    for start, end in zip(downbeats[:-1], downbeats[1:]):
        count = int(np.sum((beats >= start - tolerance) & (beats < end - tolerance)))
        key = str(count) if count in (3, 4, 5) else "other"
        histogram[key] += 1
    fraction_4beat_bars = histogram["4"] / len(bar_intervals)

    # Steadiness: coefficient of variation (std / mean) of the bar lengths.
    downbeat_interval_cv = float(np.std(bar_intervals) / np.mean(bar_intervals))

    # Comparison with the human guess.
    bpm_vs_guess_pct = None
    half_double_flag = False
    if bpm_guess:
        bpm_vs_guess_pct = 100.0 * (bpm_from_beats - bpm_guess) / bpm_guess
        for factor in (2.0, 0.5):
            if abs(bpm_from_beats - factor * bpm_guess) / (factor * bpm_guess) * 100 < QA_HALF_DOUBLE_PCT:
                half_double_flag = True

    # Verdict.
    reasons = []
    if not bpm_agree:
        reasons.append(f"beat tempo {bpm_from_beats:.1f} vs bar tempo {bpm_from_bars:.1f} differ by {beats_vs_bars_pct:.1f}%")
    if fraction_4beat_bars < QA_MIN_FOUR_BEAT_FRACTION:
        reasons.append(f"only {100 * fraction_4beat_bars:.0f}% of bars have 4 beats")
    if bpm_vs_guess_pct is not None and abs(bpm_vs_guess_pct) >= QA_MAX_GUESS_DIFF_PCT:
        reasons.append(f"tempo {bpm_from_beats:.1f} is {bpm_vs_guess_pct:+.1f}% from bpm_guess {bpm_guess}")
    if half_double_flag:
        reasons.append("tempo is half or double the bpm_guess")

    result = {
        "bpm_from_beats": float(bpm_from_beats),
        "bpm_from_bars": float(bpm_from_bars),
        "bpm_agree": bpm_agree,
        "beats_vs_bars_pct": float(beats_vs_bars_pct),
        "beats_per_bar_histogram": histogram,
        "fraction_4beat_bars": float(fraction_4beat_bars),
        "downbeat_interval_cv": downbeat_interval_cv,
        "bpm_vs_guess_pct": None if bpm_vs_guess_pct is None else float(bpm_vs_guess_pct),
        "half_double_flag": half_double_flag,
        "verdict": "PASS" if not reasons else "REVIEW",
        "reasons": reasons,
    }
    if bpm_guess is None:
        result["note"] = "no bpm_guess given; guess checks skipped"
    return result

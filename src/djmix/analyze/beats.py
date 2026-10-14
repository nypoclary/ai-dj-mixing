"""Beat and downbeat tracking with one entry point: get_beats().

Backends (chosen with config.BEAT_BACKEND, fallback order: Beat This, then librosa):
- "beat_this": Beat This neural network (default). Finds beats and downbeats.
- "librosa":   librosa.beat.beat_track finds beats. Downbeats are estimated by
               grouping beats in fours (4/4) and choosing the offset with the
               most low-frequency (kick/bass) energy.

The rest of the project only calls get_beats() and never needs to know which
backend was used. Results are cached as JSON in
data/cache/features/<track_id>/beats_<method>.json.
"""
import json
from pathlib import Path

import numpy as np

from djmix import config

BEATS_PER_BAR = 4  # project constraint: 4/4 house/EDM


def get_beats(audio_path, track_id=None, backend=None, force=False):
    """Return (beats, downbeats): two numpy arrays of times in seconds.

    audio_path: the audio file to analyze (WAV or MP3).
    track_id:   name of the cache folder. None means the file name without extension.
    backend:    "beat_this" or "librosa". None means config.BEAT_BACKEND.
    force:      True recomputes even if a cached result exists.
    """
    backend = backend or config.BEAT_BACKEND
    cache_file = cache_path(audio_path, track_id, backend)

    # 1. Use the cached result if there is one.
    if cache_file.exists() and not force:
        data = json.loads(cache_file.read_text())
        return np.array(data["beats"]), np.array(data["downbeats"])

    # 2. Otherwise run the chosen backend.
    if backend == "beat_this":
        beats, downbeats = _beats_with_beat_this(audio_path)
    elif backend == "librosa":
        beats, downbeats = _beats_with_librosa(audio_path)
    else:
        raise ValueError(f'Unknown beat backend "{backend}". Use "beat_this" or "librosa".')

    # 3. Save to the cache as JSON.
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "audio_path": str(audio_path),
        "backend": backend,
        "beats": beats.tolist(),
        "downbeats": downbeats.tolist(),
    }
    cache_file.write_text(json.dumps(data, indent=2))
    return beats, downbeats


def cache_path(audio_path, track_id=None, backend=None):
    """Return the JSON cache file used for this track and backend."""
    backend = backend or config.BEAT_BACKEND
    track_id = track_id or Path(audio_path).stem
    # Include the model name, so switching final0 <-> small0 does not reuse old results.
    method = f"beat_this_{config.BEAT_THIS_CHECKPOINT}" if backend == "beat_this" else backend
    return config.FEATURES_DIR / track_id / f"beats_{method}.json"


def _beats_with_beat_this(audio_path):
    """Run the Beat This model. Uses the GPU (cuda) if there is one, otherwise the CPU."""
    # Imported here so the librosa backend works without loading torch.
    import torch
    from beat_this.inference import File2Beats

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # dbn=False: the DBN post-processing option needs madmom, which we do not use.
    file2beats = File2Beats(checkpoint_path=config.BEAT_THIS_CHECKPOINT, device=device, dbn=False)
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

"""Load audio files and save WAV files.

Two jobs:
- load_wav() reads a WAV, optionally only a span of it. Reading a span matters because
  stem separation only needs ~2 minutes out of a 6-minute track, and reading just that
  part is much faster than loading the whole file and slicing it afterwards.
- save_wav() writes samples back out as a WAV.

Samples are always returned as a 2-D float32 array shaped (frames, channels), even for
a mono file. Keeping one shape everywhere avoids a whole class of silent bugs where a
mono file behaves differently from a stereo one.
"""
from pathlib import Path

import numpy as np
import soundfile as sf


def wav_info(path):
    """Return (duration_seconds, sample_rate, channels) without reading the audio itself.

    soundfile reads this from the WAV header, so it is instant even on a 60 MB file.
    Used to work out region bounds before deciding what to load.
    """
    info = sf.info(str(path))
    return info.duration, info.samplerate, info.channels


def load_wav(path, start_s=None, end_s=None):
    """Read a WAV file and return (samples, sample_rate).

    samples: float32 array shaped (frames, channels).
    start_s / end_s: optional span in seconds. None means the start / the end of the file.

    Only the requested span is read from disk. The span is clamped to the file, so asking
    for more than exists returns what is there rather than raising.
    """
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError(
            f'"{path}" is not a .wav file. The pipeline only reads converted WAVs. '
            "Convert first with: python scripts/convert_to_wav.py"
        )

    duration, sample_rate, _ = wav_info(path)

    # Turn the seconds into frame numbers, clamped to the file.
    start_s = 0.0 if start_s is None else max(0.0, float(start_s))
    end_s = duration if end_s is None else min(float(end_s), duration)
    if end_s <= start_s:
        raise ValueError(
            f"Empty span for {path.name}: start {start_s:.2f}s is not before end {end_s:.2f}s "
            f"(file is {duration:.2f}s long)."
        )

    start_frame = int(round(start_s * sample_rate))
    frames = int(round(end_s * sample_rate)) - start_frame

    samples, sample_rate = sf.read(
        str(path),
        start=start_frame,
        frames=frames,
        dtype="float32",
        always_2d=True,  # mono comes back as (frames, 1), not (frames,)
    )
    return samples, sample_rate


def save_wav(path, samples, sample_rate, subtype="FLOAT"):
    """Write samples to a WAV file, making the parent folder if needed.

    samples:  array shaped (frames, channels), or (frames,) for mono.
    subtype:  "FLOAT" writes 32-bit float (the default here). Stems are stored as float
              because separated stems can go slightly outside -1..+1, and 16-bit would
              clip those peaks before the renderer ever sums them. "PCM_16" is the
              smaller, lossy alternative.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    sf.write(str(path), samples, int(sample_rate), subtype=subtype)
    return path

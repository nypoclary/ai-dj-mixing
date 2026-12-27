"""Click-track overlays for checking beats by ear.

A loud, high click marks each downbeat; a quieter, lower click marks the other beats.
An optional long beep
marks the start of each phrase. The clicks are mixed over the track and saved to outputs/checks/.
"""
import librosa
import numpy as np
import soundfile as sf

from djmix import config

DOWNBEAT_GAIN = 1.0
BEAT_GAIN = 0.3
DOWNBEAT_FREQ = 1500  # Hz
BEAT_FREQ = 1000  # Hz
PHRASE_GAIN = 0.8
PHRASE_FREQ = 2500  # Hz
PHRASE_SECONDS = 0.4  # a normal click lasts 0.1 s, so this is heard as a beep
SAME_TIME = 0.05  # seconds: a beat this close to a downbeat counts as that downbeat


def make_clicks(beats, downbeats, sr, length, phrases=()):
    """Return a mono click signal of `length` samples. phrases: times that get a long beep."""
    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)

    # Beats that are not downbeats get the quiet click.
    if len(downbeats) > 0:
        distance = np.array([np.min(np.abs(downbeats - b)) for b in beats])
        other_beats = beats[distance > SAME_TIME]
    else:
        other_beats = beats

    clicks = np.zeros(length)
    if len(other_beats) > 0:
        clicks += BEAT_GAIN * librosa.clicks(times=other_beats, sr=sr, length=length, click_freq=BEAT_FREQ)
    if len(downbeats) > 0:
        clicks += DOWNBEAT_GAIN * librosa.clicks(times=downbeats, sr=sr, length=length, click_freq=DOWNBEAT_FREQ)
    if len(phrases) > 0:
        clicks += PHRASE_GAIN * librosa.clicks(times=np.asarray(phrases, dtype=float), sr=sr, length=length,
                                               click_freq=PHRASE_FREQ, click_duration=PHRASE_SECONDS)
    return clicks


def write_click_overlay(audio_path, beats, downbeats, out_path, sr=44100, phrases=()):
    """Mix clicks over the track and save as WAV, with the peak at config.OUTPUT_PEAK_DBFS."""
    y, sr = librosa.load(audio_path, sr=sr, mono=True)
    mix = 0.5 * y + make_clicks(beats, downbeats, sr, len(y), phrases)

    # Scale so the loudest sample sits exactly at the output peak (e.g. -1 dBFS).
    peak = np.max(np.abs(mix))
    if peak > 0:
        mix = mix * (10 ** (config.OUTPUT_PEAK_DBFS / 20) / peak)

    sf.write(out_path, mix.astype(np.float32), sr)
    return out_path

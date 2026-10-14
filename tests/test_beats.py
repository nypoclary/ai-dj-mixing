"""Tests for djmix.analyze.beats (the beat wrapper) and djmix.clicks."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from djmix import config
from djmix.analyze import beats as beats_module
from djmix.analyze.beats import cache_path, estimate_downbeats, get_beats
from djmix.clicks import make_clicks, write_click_overlay

SR = 22050
BPM = 124
BEAT = 60 / BPM
FIRST_BEAT = 0.5
DOWNBEAT_OFFSET = 1  # the bass note lands on beat index 1, 5, 9, ...


def write_test_track(folder, bars=16):
    """Write a simple 124 BPM track: a kick on every beat, plus a bass note on each downbeat.

    Returns (path, true_beat_times, true_downbeat_times).
    """
    n_beats = bars * 4 + DOWNBEAT_OFFSET
    y = np.zeros(int(SR * (FIRST_BEAT + n_beats * BEAT + 1)))
    t = np.arange(int(0.2 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 100 * np.exp(-t * 30)) * t) * np.exp(-t * 15) * 0.5
    bass = np.sin(2 * np.pi * 55 * t) * np.exp(-t * 5) * 0.8

    beat_times = FIRST_BEAT + np.arange(n_beats) * BEAT
    for i, time in enumerate(beat_times):
        start = int(time * SR)
        y[start:start + len(kick)] += kick
        if i % 4 == DOWNBEAT_OFFSET:
            y[start:start + len(bass)] += bass

    path = Path(folder) / "test_track.wav"
    sf.write(path, (0.8 * y / np.abs(y).max()).astype(np.float32), SR)
    return path, beat_times, beat_times[DOWNBEAT_OFFSET::4]


@pytest.fixture
def track(tmp_path, monkeypatch):
    """A test track, with the feature cache redirected into a temporary folder."""
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path / "features")
    return write_test_track(tmp_path)


def test_estimate_downbeats_picks_offset_with_most_bass(track):
    path, beat_times, true_downbeats = track
    y, _ = sf.read(path)
    downbeats = estimate_downbeats(y, SR, beat_times)
    np.testing.assert_allclose(downbeats, true_downbeats)


def test_librosa_backend_finds_tempo_and_downbeats(track):
    path, _, true_downbeats = track
    beats, downbeats = get_beats(path, backend="librosa")

    bpm = 60 / np.median(np.diff(beats))
    assert abs(bpm - BPM) < 2

    # Every detected downbeat should be close to a real downbeat.
    errors = [np.min(np.abs(true_downbeats - d)) for d in downbeats]
    assert max(errors) < 0.07


def test_second_call_uses_cache_and_force_recomputes(track, monkeypatch):
    path, _, _ = track
    first_beats, first_downbeats = get_beats(path, backend="librosa")
    assert cache_path(path, backend="librosa").exists()

    def must_not_run(audio_path):
        raise RuntimeError("backend ran although a cached result exists")

    monkeypatch.setattr(beats_module, "_beats_with_librosa", must_not_run)
    cached_beats, cached_downbeats = get_beats(path, backend="librosa")
    np.testing.assert_allclose(cached_beats, first_beats)
    np.testing.assert_allclose(cached_downbeats, first_downbeats)

    with pytest.raises(RuntimeError):
        get_beats(path, backend="librosa", force=True)


def test_unknown_backend_raises(track):
    path, _, _ = track
    with pytest.raises(ValueError):
        get_beats(path, backend="madmom")


def test_downbeat_clicks_are_louder_than_beat_clicks():
    sr = 22050
    clicks = make_clicks(beats=[0.0, 0.5, 1.0, 1.5], downbeats=[0.0], sr=sr, length=2 * sr)
    downbeat_peak = np.abs(clicks[: int(0.1 * sr)]).max()
    beat_peak = np.abs(clicks[int(0.5 * sr): int(0.6 * sr)]).max()
    assert downbeat_peak > 2 * beat_peak > 0


def test_click_overlay_peak_is_minus_1_dbfs(track, tmp_path):
    path, beat_times, true_downbeats = track
    out_path = tmp_path / "clicks.wav"
    write_click_overlay(path, beat_times, true_downbeats, out_path, sr=SR)
    y, _ = sf.read(out_path)
    peak_dbfs = 20 * np.log10(np.abs(y).max())
    assert peak_dbfs == pytest.approx(config.OUTPUT_PEAK_DBFS, abs=0.01)


def beat_this_model_is_cached():
    import torch

    name = f"beat_this-{config.BEAT_THIS_CHECKPOINT}.ckpt"
    return (Path(torch.hub.get_dir()) / "checkpoints" / name).exists()


@pytest.mark.skipif(not beat_this_model_is_cached(), reason="Beat This model not downloaded yet")
def test_beat_this_backend_returns_seconds(track):
    path, _, _ = track
    beats, downbeats = get_beats(path, backend="beat_this")
    duration = sf.info(path).duration

    assert len(beats) > 0 and len(downbeats) > 0
    assert np.all(np.diff(beats) > 0)  # sorted
    assert 0 <= beats[0] and beats[-1] <= duration  # seconds, inside the track

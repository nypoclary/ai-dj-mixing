"""Tests for djmix.analyze.beats (the beat wrapper) and djmix.clicks."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from djmix import config
from djmix.analyze import beats as beats_module
from djmix.analyze.beats import cache_path, estimate_downbeats, get_beats, qa_beats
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


# ---------------------------------------------------------------------------
# Input format and cache key
# ---------------------------------------------------------------------------

def test_non_wav_input_gives_clear_error():
    with pytest.raises(ValueError, match="convert_to_wav"):
        get_beats("data/tracks/song.mp3")


def test_cache_path_changes_with_backend_model_and_content(track, monkeypatch):
    path, _, _ = track
    base = cache_path(path, backend="beat_this", model="final0")

    assert cache_path(path, backend="librosa") != base  # other backend
    assert cache_path(path, backend="beat_this", model="final1") != base  # other model
    assert cache_path(path, backend="beat_this", model="final0") == base  # same inputs, same path

    monkeypatch.setattr(beats_module, "WRAPPER_VERSION", "999")
    assert cache_path(path, backend="beat_this", model="final0") != base  # other wrapper version
    monkeypatch.undo()

    # Same file name, different audio content -> different cache path.
    y, sr = sf.read(path)
    sf.write(path, y * 0.5, sr)
    assert cache_path(path, backend="beat_this", model="final0") != base


# ---------------------------------------------------------------------------
# qa_beats (plain arrays, no audio)
# ---------------------------------------------------------------------------

def make_grid(bpm, bars=16, start=0.5):
    """Return (beats, downbeats) for a perfect 4/4 grid."""
    beats = start + np.arange(bars * 4 + 1) * 60.0 / bpm
    return beats, beats[::4]


def test_qa_clean_124_grid_passes():
    beats, downbeats = make_grid(124)
    qa = qa_beats(beats, downbeats, bpm_guess=124)
    assert qa["verdict"] == "PASS", qa["reasons"]
    assert qa["bpm_from_beats"] == pytest.approx(124)
    assert qa["bpm_from_bars"] == pytest.approx(124)
    assert qa["fraction_4beat_bars"] == 1.0
    assert qa["downbeat_interval_cv"] == pytest.approx(0, abs=1e-9)


def test_qa_double_tempo_is_flagged():
    beats, downbeats = make_grid(248)  # tracker counted eighth notes
    qa = qa_beats(beats, downbeats, bpm_guess=124)
    assert qa["half_double_flag"] is True
    assert qa["verdict"] == "REVIEW"


def test_qa_missing_beat_in_one_bar_needs_review():
    beats, downbeats = make_grid(124)
    beats = np.delete(beats, 6)  # remove beat 3 of bar 2 (not a downbeat)
    qa = qa_beats(beats, downbeats, bpm_guess=124)
    assert qa["beats_per_bar_histogram"]["3"] == 1
    assert qa["fraction_4beat_bars"] == pytest.approx(15 / 16)
    assert qa["verdict"] == "REVIEW"


def test_qa_beats_and_downbeats_disagree_needs_review():
    beats, _ = make_grid(124)
    downbeats = beats[::2]  # a "bar" every 2 beats -> bar tempo 248
    qa = qa_beats(beats, downbeats, bpm_guess=124)
    assert qa["bpm_agree"] is False
    assert qa["verdict"] == "REVIEW"


def test_qa_tempo_is_not_biased_by_20ms_time_grid():
    # Beat This outputs times rounded to 20 ms. With 60 / median(single interval)
    # this clean 128 BPM grid read as 130.4 BPM and failed the 2% agreement check.
    beats, downbeats = make_grid(128, bars=32)
    beats = np.round(beats / 0.02) * 0.02
    downbeats = np.round(downbeats / 0.02) * 0.02
    qa = qa_beats(beats, downbeats, bpm_guess=128)
    assert qa["bpm_from_beats"] == pytest.approx(128, abs=0.5)
    assert qa["bpm_from_bars"] == pytest.approx(128, abs=0.5)
    assert qa["verdict"] == "PASS", qa["reasons"]

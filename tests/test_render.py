"""Tests for djmix.render.

Most tests build a tiny fake "stem cache" of synthetic audio in a temporary folder, so the
renderer runs end to end in under a second without touching the real 957 MB of stems and
without running demucs.

The three the brief asks for are:
  - the output peak is at or below -1 dBFS
  - the output length matches the plan
  - the same plan renders byte-identically twice
"""
import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from djmix import config
from djmix.audio_io import load_wav, save_wav
from djmix.plan import STEM_NAMES, SCHEMA_VERSION
from djmix.render import (best_lag, drum_envelope, envelope_to_samples,
                          measure_offset_and_drift, render_plan, stretch)

SR = 44100
BAR = 1.875  # seconds, one bar at 128 BPM


def kick_track(seconds, bar_seconds=BAR, sample_rate=SR, offset_s=0.0, amplitude=0.5):
    """A four-to-the-floor kick pattern: a short decaying thump on every beat."""
    n = int(seconds * sample_rate)
    audio = np.zeros((n, 2), dtype=np.float32)
    beat = bar_seconds / 4.0
    length = int(0.05 * sample_rate)
    envelope = np.exp(-np.linspace(0, 12, length))
    tone = np.sin(2 * np.pi * 60 * np.arange(length) / sample_rate) * envelope
    tone = tone / np.max(np.abs(tone)) * amplitude  # so the peak really is `amplitude`
    t = offset_s
    while int(t * sample_rate) + length < n:
        start = int(t * sample_rate)
        audio[start:start + length, 0] += tone
        audio[start:start + length, 1] += tone
        t += beat
    return audio


def make_stem_cache(tmp_path, track_id, start_s, end_s, builder=None, sample_rate=SR):
    """Write a fake separated region so the renderer can load it like a real one."""
    folder = tmp_path / track_id / f"htdemucs_v1_fake_full_{start_s}-{end_s}"
    folder.mkdir(parents=True, exist_ok=True)
    seconds = end_s - start_s
    for name in STEM_NAMES:
        if builder is not None and name == "drums":
            audio = builder(seconds)
        elif name == "drums":
            audio = kick_track(seconds)
        else:
            audio = np.zeros((int(seconds * sample_rate), 2), dtype=np.float32)
        save_wav(folder / f"{name}.wav", audio, sample_rate)
    (folder / "meta.json").write_text(json.dumps({
        "track_id": track_id, "model": "htdemucs", "wrapper_version": "1",
        "region": {"name": "full", "start_s": start_s, "end_s": end_s,
                   "duration_s": seconds},
        "sample_rate": sample_rate,
        "stems": {n: str(folder / f"{n}.wav") for n in STEM_NAMES},
    }))
    return folder


def fake_plan(length_bars=8, lead_in=2, lead_out=2, ratio=1.0, bar=BAR,
              out_gain=1.0, in_gain=1.0):
    """A plan matching the fake stem cache built by the fixture below."""
    middle = length_bars / 2.0
    envelopes = {
        "drums": {"outgoing": [[0, 1.0], [length_bars, 0.0]],
                  "incoming": [[0, 0.0], [length_bars, 1.0]]},
        "other": {"outgoing": [[0, 1.0], [length_bars, 0.0]],
                  "incoming": [[0, 0.0], [length_bars, 1.0]]},
        "bass": {"outgoing": [[0, 1.0], [middle, 1.0], [middle, 0.0], [length_bars, 0.0]],
                 "incoming": [[0, 0.0], [middle, 0.0], [middle, 1.0], [length_bars, 1.0]]},
        "vocals": {"outgoing": [[0, 1.0], [middle, 0.0], [length_bars, 0.0]],
                   "incoming": [[0, 0.0], [middle, 0.0], [length_bars, 1.0]]},
    }
    return {
        "schema_version": SCHEMA_VERSION, "planner": "test", "fallback": False,
        "rationale": "", "pair": "tA_to_tB",
        "outgoing": {"track_id": "tA", "wav": "x.wav", "bpm": 60.0 * 4 / bar,
                     "cue_s": 20.0, "cue_downbeat_index": 0,
                     "level_gain": out_gain, "lufs": -12.0},
        "incoming": {"track_id": "tB", "wav": "y.wav", "bpm": 60.0 * 4 / bar,
                     "cue_s": 5.0, "cue_downbeat_index": 0,
                     "level_gain": in_gain, "lufs": -12.0,
                     "time_stretch_ratio": ratio},
        "transition": {"length_bars": length_bars, "lead_in_bars": lead_in,
                       "lead_out_bars": lead_out, "bar_seconds": bar,
                       "length_seconds": length_bars * bar},
        "gains": {role: {name: envelopes[name][role] for name in STEM_NAMES}
                  for role in ("outgoing", "incoming")},
    }


@pytest.fixture
def stems(tmp_path, monkeypatch):
    """A fake stem cache wide enough for the default fake plan."""
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path)
    make_stem_cache(tmp_path, "tA", 0.0, 120.0)
    make_stem_cache(tmp_path, "tB", 0.0, 120.0)
    return tmp_path


# ---------------------------------------------------------------- the three required tests

def test_output_peak_is_at_or_below_minus_one_dbfs(stems, tmp_path):
    """The project constraint: nothing leaves the renderer hotter than -1 dBFS."""
    out = tmp_path / "mix.wav"
    render_plan(fake_plan(), out_path=out)
    audio, _ = load_wav(out)
    peak_dbfs = 20 * np.log10(np.max(np.abs(audio)))
    assert peak_dbfs <= config.OUTPUT_PEAK_DBFS + 0.01


def test_output_length_matches_the_plan(stems, tmp_path):
    """8 + 16 + 8 = 32 bars, measured on the outgoing track's bar length."""
    out = tmp_path / "mix.wav"
    plan = fake_plan()
    result = render_plan(plan, out_path=out)
    expected = (2 + 8 + 2) * BAR  # lead-in + transition + lead-out, from fake_plan()
    assert result["duration_s"] == pytest.approx(expected, abs=0.01)
    audio, sample_rate = load_wav(out)
    assert len(audio) / sample_rate == pytest.approx(expected, abs=0.01)


def test_the_same_plan_renders_byte_identically_twice(stems, tmp_path):
    """Determinism. demucs runs with shifts=0 and time_stretch is deterministic."""
    plan = fake_plan(ratio=1.0161)  # a real stretch, so the stretcher is exercised
    first = tmp_path / "a.wav"
    second = tmp_path / "b.wav"
    render_plan(plan, out_path=first)
    render_plan(plan, out_path=second)
    assert hashlib.sha1(first.read_bytes()).hexdigest() == \
           hashlib.sha1(second.read_bytes()).hexdigest()


# ---------------------------------------------------------------- normalisation

def test_normalisation_gain_is_reported(stems, tmp_path):
    result = render_plan(fake_plan(), out_path=tmp_path / "m.wav")
    assert result["normalise_gain"] > 0
    assert result["normalise_gain_db"] is not None
    assert result["peak_after_normalise_dbfs"] == pytest.approx(-1.0, abs=0.01)


def test_a_quiet_mix_is_turned_up_and_a_loud_one_down(stems, tmp_path):
    quiet = render_plan(fake_plan(out_gain=0.1, in_gain=0.1), out_path=tmp_path / "q.wav")
    loud = render_plan(fake_plan(out_gain=1.0, in_gain=1.0), out_path=tmp_path / "l.wav")
    assert quiet["normalise_gain"] > loud["normalise_gain"]
    # Both still land on the same output peak.
    assert quiet["peak_after_normalise_dbfs"] == pytest.approx(
        loud["peak_after_normalise_dbfs"], abs=0.01)


def test_summing_hot_stems_does_not_clip_before_normalising(tmp_path, monkeypatch):
    """Real stems peak at 1.218. Float32 has no clipping point, so this must survive."""
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path)
    hot = lambda seconds: kick_track(seconds, amplitude=1.2)
    make_stem_cache(tmp_path, "tA", 0.0, 120.0, builder=hot)
    make_stem_cache(tmp_path, "tB", 0.0, 120.0, builder=hot)
    result = render_plan(fake_plan(), out_path=tmp_path / "m.wav")
    assert result["peak_before_normalise"] > 1.0  # it really did go over
    audio, _ = load_wav(tmp_path / "m.wav")
    assert np.max(np.abs(audio)) <= 10 ** (config.OUTPUT_PEAK_DBFS / 20) + 1e-3


# ---------------------------------------------------------------- click prevention

def test_an_instant_step_is_ramped_not_jumped():
    """The bass swap steps from 1.0 to 0.0 at bar 8. Applied raw it clicks."""
    envelope = [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]
    gains = envelope_to_samples(envelope, int(16 * BAR * SR), BAR, SR, start_bar=0)
    biggest_jump = np.max(np.abs(np.diff(gains[:, 0])))
    # A raw step would be a jump of 1.0 in a single sample.
    assert biggest_jump < 0.02, f"gain jumps by {biggest_jump}, which will click"


def test_the_ramp_is_about_the_configured_length():
    envelope = [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]
    gains = envelope_to_samples(envelope, int(16 * BAR * SR), BAR, SR, start_bar=0)[:, 0]
    changing = np.where(np.abs(np.diff(gains)) > 1e-6)[0]
    ramp_ms = (changing[-1] - changing[0]) / SR * 1000
    assert ramp_ms == pytest.approx(config.RAMP_MS, abs=1.0)


def test_the_step_still_happens_where_the_plan_says():
    """The ramp is centred on the step, so the swap is not moved."""
    envelope = [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]]
    gains = envelope_to_samples(envelope, int(16 * BAR * SR), BAR, SR, start_bar=0)[:, 0]
    midpoint = int(8 * BAR * SR)
    assert gains[midpoint] == pytest.approx(0.5, abs=0.1)  # halfway through the ramp
    assert gains[midpoint - int(0.05 * SR)] == pytest.approx(1.0, abs=0.01)
    assert gains[midpoint + int(0.05 * SR)] == pytest.approx(0.0, abs=0.01)


def test_a_plain_fade_is_not_ramped():
    """A straight-line fade has no step, so nothing should be smoothed."""
    gains = envelope_to_samples([[0, 1.0], [16, 0.0]], int(16 * BAR * SR), BAR, SR, 0)[:, 0]
    assert gains[0] == pytest.approx(1.0)
    assert gains[-1] == pytest.approx(0.0, abs=0.01)
    assert np.max(np.abs(np.diff(gains))) < 1e-4


def test_the_lead_in_sits_at_full_gain():
    """start_bar is negative during the lead-in, before the envelope's first breakpoint."""
    gains = envelope_to_samples([[0, 1.0], [16, 0.0]], int(8 * BAR * SR), BAR, SR,
                                start_bar=-8)[:, 0]
    assert np.allclose(gains, 1.0, atol=1e-6)


# ---------------------------------------------------------------- time stretch

def test_a_ratio_of_one_returns_the_audio_untouched():
    audio = kick_track(2.0)
    assert stretch(audio, SR, 1.0) is audio


def test_stretching_faster_makes_the_audio_shorter():
    audio = kick_track(10.0)
    out = stretch(audio, SR, 1.05)
    assert len(out) == pytest.approx(len(audio) / 1.05, rel=0.001)


def test_stretching_slower_makes_the_audio_longer():
    audio = kick_track(10.0)
    out = stretch(audio, SR, 0.95)
    assert len(out) == pytest.approx(len(audio) / 0.95, rel=0.001)


def test_the_stretcher_is_deterministic():
    audio = kick_track(5.0)
    a = stretch(audio, SR, 1.0161)
    b = stretch(audio, SR, 1.0161)
    assert hashlib.sha1(a.tobytes()).hexdigest() == hashlib.sha1(b.tobytes()).hexdigest()


def test_the_timing_accurate_engine_is_the_one_configured():
    """high_quality=True was measured to stretch 0.12% further than asked."""
    assert config.TIME_STRETCH_HIGH_QUALITY is False


# ---------------------------------------------------------------- alignment measurement

def test_two_identical_kick_tracks_measure_zero_offset():
    audio = kick_track(30.0)
    result = measure_offset_and_drift(audio, audio, SR, BAR, 16)
    assert result["offset_ms"] == pytest.approx(0.0, abs=1.0)
    assert result["drift_ms"] == pytest.approx(0.0, abs=1.0)


def test_a_known_offset_is_recovered():
    """Shift the incoming kicks 20 ms late and the measurement should say +20 ms."""
    outgoing = kick_track(30.0)
    incoming = kick_track(30.0, offset_s=0.020)
    result = measure_offset_and_drift(outgoing, incoming, SR, BAR, 16)
    assert result["offset_ms"] == pytest.approx(20.0, abs=2.0)


def test_a_constant_offset_is_not_reported_as_drift():
    """An offset that never grows must show up as offset, with drift near zero."""
    outgoing = kick_track(30.0)
    incoming = kick_track(30.0, offset_s=0.015)
    result = measure_offset_and_drift(outgoing, incoming, SR, BAR, 16)
    assert abs(result["drift_ms"]) < 3.0


def test_a_wrong_tempo_shows_up_as_drift():
    """If the incoming track's bars are 1% long, the two pull apart as the bars pass."""
    outgoing = kick_track(30.0, bar_seconds=BAR)
    incoming = kick_track(30.0, bar_seconds=BAR * 1.002)
    result = measure_offset_and_drift(outgoing, incoming, SR, BAR, 16)
    assert result["drift_ms"] is not None
    assert abs(result["drift_ms"]) > 10.0


def test_silence_gives_no_answer_rather_than_a_wrong_one():
    outgoing = kick_track(30.0)
    silence = np.zeros_like(outgoing)
    lag, confidence = best_lag(drum_envelope(outgoing, SR), drum_envelope(silence, SR),
                               0, int(8 * BAR * 1000))
    assert lag is None


def test_the_envelope_follows_loudness_not_pitch():
    """Two tones an octave apart with the same shape give the same envelope."""
    n = int(1.0 * SR)
    shape = np.exp(-np.linspace(0, 5, n))
    low = (np.sin(2 * np.pi * 60 * np.arange(n) / SR) * shape)[:, None].repeat(2, axis=1)
    high = (np.sin(2 * np.pi * 120 * np.arange(n) / SR) * shape)[:, None].repeat(2, axis=1)
    a = drum_envelope(low.astype(np.float32), SR)
    b = drum_envelope(high.astype(np.float32), SR)
    assert np.corrcoef(a, b)[0, 1] > 0.99


# ---------------------------------------------------------------- stem loading

def test_a_span_outside_the_separated_region_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path)
    make_stem_cache(tmp_path, "tA", 0.0, 30.0)
    make_stem_cache(tmp_path, "tB", 0.0, 120.0)
    with pytest.raises(ValueError, match="no single separated region"):
        render_plan(fake_plan(), out_path=tmp_path / "m.wav")


def test_a_track_with_no_stems_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path)
    make_stem_cache(tmp_path, "tA", 0.0, 120.0)
    with pytest.raises(FileNotFoundError, match="separate_all.py"):
        render_plan(fake_plan(), out_path=tmp_path / "m.wav")


def test_the_output_is_16_bit_stereo_at_the_project_sample_rate(stems, tmp_path):
    out = tmp_path / "m.wav"
    render_plan(fake_plan(), out_path=out)
    info = sf.info(str(out))
    assert info.samplerate == config.SAMPLE_RATE
    assert info.channels == config.CHANNELS
    assert info.subtype == "PCM_16"

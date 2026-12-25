"""Tests for djmix.separate and djmix.audio_io.

These test the PURE LOGIC only - region maths and cache keys. Demucs itself is never run,
because separating real audio takes minutes and would make the test suite unusable. The
separation itself is checked by listening to the stems (see PROJECT_LOG).

The region cases below use the real track lengths from this project, so they are the cases
that actually occur: t01 4:06, t02 6:19, t04 3:18.
"""
import numpy as np
import pytest

from djmix import config
from djmix.audio_io import load_wav, save_wav, wav_info
from djmix.separate import cache_dir, needed_regions, region_bounds, roles_from_pairs

T01_SECONDS = 246.4  # Calvin Harris - Feel So Close
T02_SECONDS = 378.9  # deadmau5 - Fifths
T04_SECONDS = 198.4  # Avicii - Levels


# ---------------------------------------------------------------- region_bounds

def test_incoming_region_is_the_start_of_the_track():
    start, end = region_bounds(T02_SECONDS, "incoming", region_seconds=120.0)
    assert (start, end) == (0.0, 120.0)


def test_outgoing_region_is_the_end_of_the_track():
    start, end = region_bounds(T02_SECONDS, "outgoing", region_seconds=120.0)
    assert (start, end) == pytest.approx((258.9, 378.9))


def test_region_of_a_short_track_is_the_whole_track():
    """A track shorter than the region length cannot give more than it has."""
    assert region_bounds(90.0, "incoming", region_seconds=120.0) == (0.0, 90.0)
    assert region_bounds(90.0, "outgoing", region_seconds=120.0) == (0.0, 90.0)


def test_unknown_role_raises():
    with pytest.raises(ValueError, match="Unknown role"):
        region_bounds(T01_SECONDS, "sideways")


# ---------------------------------------------------------------- needed_regions

def test_track_with_one_role_gets_one_region():
    assert needed_regions(T02_SECONDS, ["incoming"], region_seconds=120.0) == [
        ("head", 0.0, 120.0)
    ]


def test_long_track_in_both_roles_gets_two_separate_regions():
    """t02 is 6:19, so its first and last two minutes do not touch."""
    regions = needed_regions(T02_SECONDS, ["incoming", "outgoing"], region_seconds=120.0)
    assert len(regions) == 2
    assert regions[0] == ("head", 0.0, 120.0)
    assert regions[1][0] == "tail"
    assert regions[1][1] == pytest.approx(258.9)


def test_t01_regions_do_not_overlap_despite_only_a_small_gap():
    """t01 is 4:06: head 0-120 and tail 126.4-246.4 leave a 6.4 s gap, so they stay separate."""
    regions = needed_regions(T01_SECONDS, ["incoming", "outgoing"], region_seconds=120.0)
    assert [r[0] for r in regions] == ["head", "tail"]
    head_end, tail_start = regions[0][2], regions[1][1]
    assert tail_start > head_end


def test_short_track_in_both_roles_becomes_one_full_region():
    """t04 is 3:18, so head 0-120 and tail 78.4-198.4 overlap. One full region instead."""
    regions = needed_regions(T04_SECONDS, ["incoming", "outgoing"], region_seconds=120.0)
    assert regions == [("full", 0.0, T04_SECONDS)]


def test_regions_never_cover_the_same_audio_twice():
    """The whole point of merging: no second of audio is separated twice."""
    for duration in [150.0, 198.4, 240.0, 246.4, 300.0, 378.9]:
        regions = needed_regions(duration, ["incoming", "outgoing"], region_seconds=120.0)
        spans = sorted((start, end) for _, start, end in regions)
        for (_, earlier_end), (later_start, _) in zip(spans, spans[1:]):
            assert later_start >= earlier_end, f"regions overlap at {duration}s: {regions}"


def test_no_roles_raises():
    with pytest.raises(ValueError, match="No roles"):
        needed_regions(T01_SECONDS, [])


def test_unknown_role_in_needed_regions_raises():
    with pytest.raises(ValueError, match="Unknown roles"):
        needed_regions(T01_SECONDS, ["incoming", "backwards"])


# ---------------------------------------------------------------- roles_from_pairs

def test_v0_pairs_make_every_track_both_incoming_and_outgoing():
    """The three v0 pairs form a cycle, so each track plays both roles."""
    roles = roles_from_pairs(config.V0_PAIRS)
    assert set(roles) == {"t01", "t02", "t04"}
    for track_id, track_roles in roles.items():
        assert track_roles == {"incoming", "outgoing"}, track_id


def test_a_single_pair_gives_one_role_each():
    roles = roles_from_pairs([("t01", "t02")])
    assert roles == {"t01": {"outgoing"}, "t02": {"incoming"}}


# ---------------------------------------------------------------- cache_dir

def write_silence(path, seconds=1.0, sample_rate=44100):
    """Make a small real WAV so cache_dir can hash actual file bytes."""
    frames = int(seconds * sample_rate)
    return save_wav(path, np.zeros((frames, 2), dtype=np.float32), sample_rate)


def test_cache_dir_changes_with_content_model_and_region(tmp_path, monkeypatch):
    """Anything that changes the stems must change the cache folder, and nothing else."""
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path / "stems")
    wav = write_silence(tmp_path / "a.wav")

    base = cache_dir(wav, "t01", "head", 0.0, 120.0)

    # Same inputs -> same folder (otherwise the cache would never hit).
    assert cache_dir(wav, "t01", "head", 0.0, 120.0) == base

    # A different region, model or track must not reuse the same folder.
    assert cache_dir(wav, "t01", "tail", 126.4, 246.4) != base
    assert cache_dir(wav, "t01", "head", 0.0, 90.0) != base
    assert cache_dir(wav, "t01", "head", 0.0, 120.0, model="htdemucs_ft") != base
    assert cache_dir(wav, "t02", "head", 0.0, 120.0) != base

    # Edited audio under the same name must not reuse the old stems.
    different = write_silence(tmp_path / "b.wav", seconds=2.0)
    assert cache_dir(different, "t01", "head", 0.0, 120.0) != base


def test_cache_dir_is_inside_the_track_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STEMS_DIR", tmp_path / "stems")
    wav = write_silence(tmp_path / "a.wav")
    folder = cache_dir(wav, "t01", "head", 0.0, 120.0)
    assert folder.parent.name == "t01"
    assert "htdemucs" in folder.name


# ---------------------------------------------------------------- audio_io

def test_load_wav_reads_only_the_requested_span(tmp_path):
    """Loading 1 s out of a 3 s file returns 1 s, starting where we asked."""
    sample_rate = 44100
    # A ramp, so each sample's value says where it came from.
    ramp = np.linspace(0.0, 1.0, 3 * sample_rate, dtype=np.float32)[:, None]
    ramp = np.repeat(ramp, 2, axis=1)
    path = save_wav(tmp_path / "ramp.wav", ramp, sample_rate)

    samples, sr = load_wav(path, start_s=1.0, end_s=2.0)
    assert sr == sample_rate
    assert samples.shape == (sample_rate, 2)
    # The first sample read should match the original sample at 1 second.
    assert samples[0, 0] == pytest.approx(ramp[sample_rate, 0], abs=1e-6)


def test_load_wav_whole_file_by_default(tmp_path):
    sample_rate = 44100
    audio = np.zeros((2 * sample_rate, 2), dtype=np.float32)
    path = save_wav(tmp_path / "x.wav", audio, sample_rate)
    samples, _ = load_wav(path)
    assert samples.shape == (2 * sample_rate, 2)


def test_load_wav_clamps_a_span_past_the_end(tmp_path):
    """Asking for more than the file holds returns what is there, without raising."""
    sample_rate = 44100
    path = save_wav(tmp_path / "x.wav", np.zeros((sample_rate, 2), dtype=np.float32), sample_rate)
    samples, _ = load_wav(path, start_s=0.5, end_s=99.0)
    assert samples.shape == (sample_rate // 2, 2)


def test_load_wav_rejects_an_empty_span(tmp_path):
    sample_rate = 44100
    path = save_wav(tmp_path / "x.wav", np.zeros((sample_rate, 2), dtype=np.float32), sample_rate)
    with pytest.raises(ValueError, match="Empty span"):
        load_wav(path, start_s=0.8, end_s=0.2)


def test_load_wav_rejects_non_wav(tmp_path):
    mp3 = tmp_path / "x.mp3"
    mp3.write_bytes(b"not really an mp3")
    with pytest.raises(ValueError, match="not a .wav file"):
        load_wav(mp3)


def test_save_wav_round_trip_keeps_float_values(tmp_path):
    """Stems are saved as float, so values outside -1..+1 must survive without clipping."""
    sample_rate = 44100
    loud = np.full((100, 2), 1.4, dtype=np.float32)
    path = save_wav(tmp_path / "loud.wav", loud, sample_rate)
    back, _ = load_wav(path)
    assert back.max() == pytest.approx(1.4, abs=1e-6)


def test_wav_info_matches_what_was_written(tmp_path):
    sample_rate = 44100
    path = save_wav(tmp_path / "x.wav", np.zeros((sample_rate * 3, 2), dtype=np.float32), sample_rate)
    duration, sr, channels = wav_info(path)
    assert duration == pytest.approx(3.0)
    assert sr == sample_rate
    assert channels == 2

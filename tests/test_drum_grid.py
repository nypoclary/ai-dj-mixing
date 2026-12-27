"""Tests for the second beat check, from the drum hits. All songs here are made up."""
import json

import numpy as np
import pytest

from djmix.dnb import analyze
from djmix.dnb.drum_grid import drum_grid
from djmix.dnb.grid_repair import GridRejected, downbeats_from_beats

BEAT = 60.0 / 174.0
LENGTH = 200.0
TIMES = np.arange(0.0, LENGTH, 0.004)


def hits(beats, level=10.0):
    """Drum strength over time: a short peak on every beat above a low floor."""
    strength = np.full(len(TIMES), 1.0)
    for b in beats:
        strength += level * np.exp(-((TIMES - b) / 0.008) ** 2)
    return strength


def beats_at(bpm=174.0, start=0.1, end=LENGTH):
    return np.arange(start, end, 60.0 / bpm)


def noisy(times, seed=0):
    return np.sort(np.random.default_rng(seed).uniform(times[0], times[-1], len(times)))


def test_a_quiet_breakdown_does_not_refuse_a_steady_song():
    beats = beats_at()
    quiet = (beats > 60) & (beats < 105)
    tracker = np.sort(np.concatenate([beats[~quiet], noisy(beats[quiet])]))  # lost in there
    grid = drum_grid(tracker, beats[2::4], LENGTH, TIMES, hits(beats[~quiet]))
    assert grid["bpm"] == pytest.approx(174.0, abs=0.02)
    assert grid["report"]["usable_fraction"] > 0.98 and grid["report"]["quiet_windows"] >= 2
    json.dumps(grid["report"])  # it is saved as JSON
    # Every true beat is there, also inside the breakdown, and beat 1 is the tracker's.
    assert np.abs(grid["beats"][:, None] - beats[None, :]).min(axis=0).max() < 0.012
    first = downbeats_from_beats(grid["beats"], grid["first_beat_position"])[0]
    assert abs((first - beats[2] + 2 * BEAT) % (4 * BEAT) - 2 * BEAT) < 0.012


def test_only_the_part_before_a_tempo_change_is_used():
    first, second = beats_at(end=130), beats_at(100.0, 130.0)
    both = np.concatenate([first, second])
    grid = drum_grid(both, first[::4], LENGTH, TIMES, hits(both))
    begin, end = grid["report"]["usable_s"]
    assert begin < 1 and 110 < end <= 141 and grid["report"]["usable_fraction"] < 0.75


def test_a_short_steady_part_is_refused():
    both = np.concatenate([beats_at(end=60), beats_at(100.0, 60.0)])
    with pytest.raises(GridRejected, match="bars long"):
        drum_grid(both, both[::4], LENGTH, TIMES, hits(both))


def test_house_music_is_refused():
    beats = beats_at(125.0)
    with pytest.raises(GridRejected):
        drum_grid(beats, beats[::4], LENGTH, TIMES, hits(beats))


def test_a_slowly_changing_tempo_is_refused():
    beats = np.cumsum(60.0 / np.linspace(171.0, 177.0, 570))
    beats = beats[beats < LENGTH]
    with pytest.raises(GridRejected):
        drum_grid(beats, beats[::4], LENGTH, TIMES, hits(beats))


def test_the_beat_tracker_must_agree():
    beats = beats_at()
    with pytest.raises(GridRejected, match="agrees with only"):
        drum_grid(beats_at(120.0), beats[::4], LENGTH, TIMES, hits(beats))


def test_no_drums_at_all_is_refused():
    with pytest.raises(GridRejected):
        drum_grid(beats_at(), beats_at()[::4], LENGTH, TIMES, np.ones(len(TIMES)))


@pytest.fixture
def song(monkeypatch):
    """steady_grid() on a made-up song. song(tracker beats, downbeats, hits)."""
    def run(tracker, downbeats, strength):
        monkeypatch.setattr(analyze, "wav_info", lambda wav: (LENGTH, 44100, 2))
        monkeypatch.setattr(analyze, "get_beats", lambda wav, track_id: (tracker, downbeats))
        monkeypatch.setattr(analyze.librosa, "load", lambda *a, **k: (None, 16000))
        monkeypatch.setattr(analyze.librosa.onset, "onset_strength", lambda **k: strength)
        return analyze.steady_grid("x", "x.wav")[1]
    # 64 samples at 16 kHz are 4 ms, the step of TIMES.
    return run


def test_a_song_that_passes_the_first_check_never_needs_the_second(song, monkeypatch):
    monkeypatch.setattr(analyze, "drum_grid", lambda *a: pytest.fail("not needed"))
    beats = beats_at()
    assert "method" not in song(beats, beats[::4], hits(beats))["report"]


def test_the_second_check_saves_a_song_and_both_reasons_are_given(song):
    beats = beats_at()
    lost = np.sort(np.concatenate([beats[:300:4], noisy(beats[300::4])]))
    assert song(beats, lost, hits(beats))["report"]["method"] == "drum_hits"
    house = beats_at(125.0)
    with pytest.raises(GridRejected, match="fit one grid.*Second check, by the drums"):
        song(house, house[::4], hits(house))

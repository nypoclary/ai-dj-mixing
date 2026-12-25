"""Tests for the step 4 analysis modules: key, energy and structure.

All on synthetic signals, so they run in about a second and never touch demucs.
"""
import numpy as np
import pytest

from djmix import config
from djmix.analyze.energy import (SILENCE_DBFS, active_spans, activity_from_levels,
                                  bar_spans, levels_per_bar, rms_dbfs)
from djmix.analyze.key import (MAJOR_PROFILE, MINOR_PROFILE, camelot_code, clash_score,
                               key_from_chroma, keys_are_compatible, parse_camelot)
from djmix.analyze.structure import block_for_bar, fixed_16bar_blocks

SR = 44100
BAR = 1.875


# ---------------------------------------------------------------- key

def test_a_perfect_major_profile_is_identified():
    """Feed the C major profile itself: the answer must be C major."""
    result = key_from_chroma(MAJOR_PROFILE)
    assert result["name"] == "C major"
    assert result["camelot"] == "8B"
    assert result["correlation"] == pytest.approx(1.0, abs=1e-6)


def test_a_perfect_minor_profile_is_identified():
    result = key_from_chroma(MINOR_PROFILE)
    assert result["name"] == "C minor"
    assert result["camelot"] == "5A"


def test_a_rotated_profile_gives_the_rotated_tonic():
    """Rotating the major profile by 7 semitones should give G major."""
    result = key_from_chroma(np.roll(MAJOR_PROFILE, 7))
    assert result["name"] == "G major"
    assert result["camelot"] == "9B"


def test_every_tonic_is_recovered():
    for tonic_index in range(12):
        result = key_from_chroma(np.roll(MAJOR_PROFILE, tonic_index))
        assert result["mode"] == "major"
        assert result["correlation"] == pytest.approx(1.0, abs=1e-6)


def test_confidence_is_the_gap_to_the_runner_up():
    """A clean profile wins by a wide margin; its confidence must be that margin."""
    result = key_from_chroma(MAJOR_PROFILE)
    assert result["confidence"] == pytest.approx(
        result["correlation"] - result["runner_up_correlation"], abs=1e-6)
    assert result["confidence"] > 0


def test_a_flat_chroma_raises_rather_than_guessing():
    with pytest.raises(ValueError, match="no key"):
        key_from_chroma(np.ones(12))


def test_wrong_chroma_length_raises():
    with pytest.raises(ValueError, match="12 numbers"):
        key_from_chroma(np.ones(7))


# ---------------------------------------------------------------- Camelot and clash

def test_c_major_is_8b_and_a_minor_is_8a():
    """The two anchors of the Camelot wheel."""
    assert camelot_code("C", "major") == "8B"
    assert camelot_code("A", "minor") == "8A"


def test_identical_keys_do_not_clash():
    assert clash_score("8A", "8A") == 0


def test_relative_major_and_minor_are_compatible():
    """8A and 8B share all their notes, so they mix."""
    assert clash_score("8A", "8B") == 1
    assert keys_are_compatible("8A", "8B")


def test_one_step_round_the_wheel_is_compatible():
    assert clash_score("8A", "9A") == 1
    assert clash_score("8A", "7A") == 1
    assert keys_are_compatible("8A", "9A")


def test_the_wheel_wraps_around():
    """12 and 1 are neighbours, not eleven hours apart."""
    assert clash_score("12A", "1A") == 1
    assert clash_score("1A", "12A") == 1


def test_the_opposite_side_of_the_wheel_is_the_worst_case():
    assert clash_score("8A", "2A") == 6
    assert not keys_are_compatible("8A", "2A")


def test_the_clash_score_is_symmetric():
    for a in ("1A", "5B", "8A", "12B"):
        for b in ("2A", "7B", "8B", "11A"):
            assert clash_score(a, b) == clash_score(b, a)


def test_a_mode_difference_adds_exactly_one():
    assert clash_score("8B", "10B") == 2
    assert clash_score("8B", "10A") == 3


def test_a_bad_camelot_code_raises():
    for bad in ("8C", "13A", "A8", "", "xx"):
        with pytest.raises(ValueError, match="Camelot"):
            parse_camelot(bad)


def test_the_real_detected_keys_score_as_expected():
    """t02 and t04 both came out E major (12B); t01 came out G major (9B)."""
    assert clash_score("12B", "12B") == 0          # t02 -> t04
    assert clash_score("9B", "12B") == 3           # t01 -> t02
    assert keys_are_compatible("12B", "12B")
    assert not keys_are_compatible("9B", "12B")


# ---------------------------------------------------------------- energy

def test_silence_reads_as_the_silence_floor():
    assert rms_dbfs(np.zeros(1000)) == SILENCE_DBFS


def test_full_scale_square_wave_reads_as_zero_dbfs():
    assert rms_dbfs(np.ones(1000)) == pytest.approx(0.0, abs=1e-9)


def test_halving_the_amplitude_drops_six_db():
    loud = rms_dbfs(np.ones(1000))
    quiet = rms_dbfs(np.ones(1000) * 0.5)
    assert loud - quiet == pytest.approx(6.02, abs=0.01)


def test_an_empty_slice_reads_as_silence():
    assert rms_dbfs(np.array([])) == SILENCE_DBFS


def test_bar_spans_skips_bars_outside_the_region():
    downbeats = [0.0, 2.0, 4.0, 6.0, 8.0]
    spans = bar_spans(downbeats, start_s=2.0, end_s=6.0)
    assert [s[0] for s in spans] == [1, 2]  # original indices are kept


def test_bar_indices_keep_counting_from_the_first_downbeat():
    """So a bar index in a feature summary still matches the track's downbeat list."""
    downbeats = [10.0, 12.0, 14.0, 16.0, 18.0]
    spans = bar_spans(downbeats, start_s=14.0)
    assert spans[0][0] == 2


def test_levels_per_bar_finds_a_loud_bar_among_quiet_ones():
    downbeats = [0.0, 1.0, 2.0, 3.0]
    audio = np.full((3 * SR, 2), 0.01, dtype=np.float32)
    audio[SR:2 * SR] = 0.5  # bar 1 is loud
    levels = levels_per_bar(audio, SR, bar_spans(downbeats))
    assert levels[1] > levels[0] + 20
    assert levels[1] > levels[2] + 20


def test_levels_per_bar_respects_where_the_audio_starts():
    """A stem file begins partway into a track; without this every bar is read wrong."""
    downbeats = [100.0, 101.0, 102.0]
    audio = np.zeros((2 * SR, 2), dtype=np.float32)
    audio[:SR] = 0.5  # the first second of the FILE is the bar at t=100
    levels = levels_per_bar(audio, SR, bar_spans(downbeats), audio_start_s=100.0)
    assert levels[0] > -10
    assert levels[1] == SILENCE_DBFS


def test_activity_is_the_level_against_a_threshold():
    assert activity_from_levels([-20.0, -50.0, -39.0], -40.0) == [True, False, True]


def test_active_spans_groups_consecutive_bars():
    downbeats = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    spans = bar_spans(downbeats)
    runs = active_spans(spans, [False, True, True, False, True])
    assert runs == [(1.0, 3.0), (4.0, 5.0)]


def test_a_run_reaching_the_end_is_closed():
    downbeats = [0.0, 1.0, 2.0]
    runs = active_spans(bar_spans(downbeats), [True, True])
    assert runs == [(0.0, 2.0)]


def test_the_activity_thresholds_exist_in_config():
    assert isinstance(config.VOCAL_ACTIVE_DBFS, float)
    assert isinstance(config.BASS_ACTIVE_DBFS, float)


# ---------------------------------------------------------------- structure

def test_sixty_four_bars_make_four_complete_blocks():
    downbeats = [i * BAR for i in range(65)]
    blocks = fixed_16bar_blocks(downbeats)
    assert len(blocks) == 4
    assert all(b["complete"] for b in blocks)
    assert all(b["n_bars"] == 16 for b in blocks)


def test_a_short_final_block_is_marked_incomplete():
    """A half block at the end of a track is not a real 16-bar phrase."""
    downbeats = [i * BAR for i in range(25)]  # 24 bars
    blocks = fixed_16bar_blocks(downbeats)
    assert len(blocks) == 2
    assert blocks[0]["complete"] is True
    assert blocks[1]["complete"] is False
    assert blocks[1]["n_bars"] == 8


def test_blocks_start_on_the_right_bars():
    downbeats = [i * BAR for i in range(33)]
    blocks = fixed_16bar_blocks(downbeats)
    assert [b["start_bar"] for b in blocks] == [0, 16]
    assert blocks[0]["start_s"] == pytest.approx(0.0)
    assert blocks[1]["start_s"] == pytest.approx(16 * BAR)


def test_too_few_downbeats_gives_no_blocks():
    assert fixed_16bar_blocks([1.0]) == []
    assert fixed_16bar_blocks([]) == []


def test_block_for_bar_finds_the_right_block():
    downbeats = [i * BAR for i in range(33)]
    blocks = fixed_16bar_blocks(downbeats)
    assert block_for_bar(blocks, 0) == 0
    assert block_for_bar(blocks, 15) == 0
    assert block_for_bar(blocks, 16) == 1
    assert block_for_bar(blocks, 999) is None


def test_a_region_limits_which_bars_are_used():
    downbeats = [i * BAR for i in range(65)]
    blocks = fixed_16bar_blocks(downbeats, start_s=16 * BAR, end_s=48 * BAR)
    assert sum(b["n_bars"] for b in blocks) == 32


def test_a_zero_block_size_raises():
    with pytest.raises(ValueError, match="at least 1"):
        fixed_16bar_blocks([0.0, 1.0, 2.0], bars_per_block=0)


# ---------------------------------------------------------------- relatives vs parallels

def test_relative_keys_share_a_camelot_number():
    """8A and 8B contain the same notes, so chroma cannot separate them."""
    from djmix.analyze.key import are_relatives
    assert are_relatives("8A", "8B")
    assert are_relatives("12B", "12A")
    assert not are_relatives("8A", "9A")   # neighbours, not relatives
    assert not are_relatives("8A", "8A")   # the same key is not its own relative


def test_parallel_keys_share_a_tonic_but_not_a_mode():
    """E major and E minor differ in three of seven notes: a real error, not ambiguity."""
    from djmix.analyze.key import are_parallels
    assert are_parallels("E major", "E minor")
    assert are_parallels("C minor", "C major")
    assert not are_parallels("E major", "E major")
    assert not are_parallels("G major", "E minor")   # these are relatives, not parallels


def test_the_t02_error_is_a_parallel_not_a_relative():
    """Detected E major against a published E minor: the case found on Fifths."""
    from djmix.analyze.key import are_parallels, are_relatives
    assert are_parallels("E major", "E minor")
    assert not are_relatives("12B", "9A")


def test_a_parallel_error_costs_four_on_the_wheel():
    """E major (12B) against E minor (9A): three hours apart plus a mode difference."""
    assert clash_score("12B", "9A") == 4


def test_the_t01_detection_matches_its_published_key_exactly():
    assert clash_score("9B", "9B") == 0


def test_the_published_keys_change_two_of_the_three_pair_verdicts():
    """Measured: the single wrong key flips the compatibility answer on two pairs."""
    detected = {"t01": "9B", "t02": "12B", "t04": "12B"}
    published = {"t01": "9B", "t02": "9A", "t04": "12B"}
    pairs = [("t01", "t02"), ("t02", "t04"), ("t04", "t01")]
    disagreements = [
        pair for pair in pairs
        if keys_are_compatible(detected[pair[0]], detected[pair[1]])
        != keys_are_compatible(published[pair[0]], published[pair[1]])
    ]
    assert len(disagreements) == 2
    assert ("t01", "t02") in disagreements   # published says OK, detected says no
    assert ("t02", "t04") in disagreements   # detected says perfect, published says clash


# ---------------------------------------------------------------- detected boundaries

def make_bars(count, first_bar=0, bar=BAR):
    """(bar_index, start_s, end_s) for `count` bars."""
    return [(first_bar + i, i * bar, (i + 1) * bar) for i in range(count)]


def test_a_steady_track_has_no_boundaries():
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    assert detect_boundaries(spans, [-12.0] * 32, [True] * 32) == []


def test_a_bass_entry_is_detected():
    """The case that matters: t02's bass starts at bar 16."""
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    bass = [False] * 16 + [True] * 16
    found = detect_boundaries(spans, [-12.0] * 32, bass)
    assert [b["bar"] for b in found] == [16]
    assert "bass" in found[0]["reason"]


def test_a_bass_exit_is_detected_too():
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    bass = [True] * 8 + [False] * 24
    assert [b["bar"] for b in detect_boundaries(spans, [-12.0] * 32, bass)] == [8]


def test_an_energy_jump_is_detected():
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    energy = [-20.0] * 16 + [-10.0] * 16   # a 10 dB jump at bar 16
    found = detect_boundaries(spans, energy, [True] * 32)
    assert [b["bar"] for b in found] == [16]
    assert found[0]["reason"] == "energy"
    assert found[0]["energy_change_db"] == pytest.approx(10.0)


def test_a_small_energy_wobble_is_ignored():
    """1 dB is not a section change; the threshold is 3 dB."""
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    energy = [-20.0] * 16 + [-19.0] * 16
    assert detect_boundaries(spans, energy, [True] * 32) == []


def test_a_boundary_is_snapped_to_the_eight_bar_grid():
    """A change at bar 17 belongs on the phrase line at bar 16."""
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    bass = [False] * 17 + [True] * 15
    assert [b["bar"] for b in detect_boundaries(spans, [-12.0] * 32, bass)] == [16]


def test_a_change_at_bar_20_snaps_up_to_24():
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(40)
    bass = [False] * 21 + [True] * 19
    assert [b["bar"] for b in detect_boundaries(spans, [-12.0] * 40, bass)] == [24]


def test_nearby_changes_collapse_into_one_boundary():
    """Energy and bass both moving around bar 16 should give one boundary, not two."""
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    energy = [-20.0] * 16 + [-10.0] * 16
    bass = [False] * 17 + [True] * 15
    found = detect_boundaries(spans, energy, bass)
    assert len(found) == 1
    assert found[0]["bar"] == 16
    assert "bass" in found[0]["reason"] and "energy" in found[0]["reason"]


def test_both_causes_are_named_when_they_coincide():
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32)
    energy = [-20.0] * 16 + [-10.0] * 16
    bass = [False] * 16 + [True] * 16
    assert detect_boundaries(spans, energy, bass)[0]["reason"] == "bass+energy"


def test_bar_indices_are_kept_from_the_original_grid():
    """A region starting at bar 100 must report boundaries in the track's own numbering."""
    from djmix.analyze.structure import detect_boundaries
    spans = make_bars(32, first_bar=100)
    bass = [False] * 16 + [True] * 16
    assert [b["bar"] for b in detect_boundaries(spans, [-12.0] * 32, bass)] == [116]


def test_mismatched_input_lengths_raise():
    from djmix.analyze.structure import detect_boundaries
    with pytest.raises(ValueError, match="same length"):
        detect_boundaries(make_bars(10), [-12.0] * 9, [True] * 10)


def test_too_few_bars_gives_no_boundaries():
    from djmix.analyze.structure import detect_boundaries
    assert detect_boundaries(make_bars(1), [-12.0], [True]) == []


def test_a_zero_snap_raises():
    from djmix.analyze.structure import detect_boundaries
    with pytest.raises(ValueError, match="at least 1"):
        detect_boundaries(make_bars(10), [-12.0] * 10, [True] * 10, snap_bars=0)


def test_the_fixed_blocks_are_still_produced_alongside():
    """Detection does not replace the fallback; both must exist."""
    downbeats = [i * BAR for i in range(33)]
    assert len(fixed_16bar_blocks(downbeats)) == 2

"""Tests for the drum and bass version (djmix.dnb). All audio here is synthetic."""
import copy
import importlib.util

import numpy as np
import pytest

from djmix import config
from djmix.dnb.beat_one import kick_offset_s, phrase_origin, score_positions
from djmix.dnb.grid_repair import GridRejected, downbeats_from_beats, repair_grid
from djmix.dnb.analyze import bar_at, drops_on_any_bar, find_drops
from djmix.dnb.planner import choose_cues, dnb_envelopes
from djmix.dnb.profile import PROFILE, RULES, read_tracks
from djmix.dnb.validate_dnb import validate_dnb
from djmix.plan import SCHEMA_VERSION

BAR = 240.0 / 174.0
BEAT = BAR / 4
RATE = 22050


# ------------------------------------------------------------- grid repair

def true_downbeats(bars=140, start=0.23):
    return start + np.arange(bars) * BAR


def test_repair_fixes_half_tempo_gaps_and_duplicates():
    truth = true_downbeats()
    broken = np.concatenate([truth[:60:2], truth[60:], truth[70:80] + 0.08])
    broken = np.round(np.sort(broken) / 0.02) * 0.02  # Beat This's 20 ms steps
    grid = repair_grid(broken, 200.0)
    assert grid["bpm"] == pytest.approx(174.0, abs=0.02)
    repaired = downbeats_from_beats(grid["beats"], grid["first_beat_position"])
    for t in truth:
        assert np.min(np.abs(repaired - t)) < 0.008
    assert np.allclose(np.diff(repaired), BAR, atol=1e-3)
    assert grid["report"]["duplicates_or_strays_removed"] == 10
    assert grid["report"]["bars_filled_in"] >= 29


def test_repair_rejects_random_downbeats():
    times = np.sort(np.random.default_rng(0).uniform(0, 200, 140))
    with pytest.raises(GridRejected, match="fit one grid"):
        repair_grid(times, 200.0)


def test_repair_rejects_a_tempo_change():
    first = np.arange(70) * BAR
    second = first[-1] + np.arange(1, 71) * 240.0 / 171.0
    with pytest.raises(GridRejected):
        repair_grid(np.concatenate([first, second]), 200.0)


def test_repair_rejects_a_long_stretch_without_support():
    truth = true_downbeats()
    with pytest.raises(GridRejected, match="in a row"):
        repair_grid(np.concatenate([truth[:50], truth[62:]]), 200.0)


def test_repair_rejects_house_tempo_and_too_few_downbeats():
    with pytest.raises(GridRejected):
        repair_grid(np.arange(100) * 240.0 / 125.0, 200.0)
    with pytest.raises(GridRejected, match="8 are needed"):
        repair_grid(true_downbeats(5), 200.0)


def test_repair_rejects_audio_that_drifts():
    onset_times = np.arange(0, 200, 0.003)
    hits = np.arange(0.23, 200, BEAT * 1.0002)  # 40 ms late by the end
    strength = np.zeros(len(onset_times))
    strength[np.searchsorted(onset_times, hits[:-1])] = 1.0
    with pytest.raises(GridRejected, match="against the grid"):
        repair_grid(true_downbeats(), 200.0, onset_times, strength)


@pytest.mark.parametrize("shift", [0, 1, 2, 3])
def test_manual_shift_moves_beat_one_later(shift):
    beats = np.arange(400) * BEAT
    assert downbeats_from_beats(beats, 0, shift)[0] == pytest.approx(shift * BEAT)


# ------------------------------------------------------------- beat 1

def hit(freq, seconds, noise=0.0):
    n = int(seconds * RATE)
    tone = np.sin(2 * np.pi * freq * np.arange(n) / RATE)
    tone += noise * np.random.default_rng(1).normal(size=n)
    return tone * np.exp(-np.linspace(0, 8, n))


def two_step(bars, offset_beats, loud_from_bar=16, kicks=(0, 10), snares=(4, 12)):
    """Drums whose bar 0 starts offset_beats beats in; quiet before loud_from_bar."""
    audio = np.zeros(int((bars + 2) * BAR * RATE))
    kick, snare = hit(60, 0.08), hit(200, 0.08, noise=0.4)
    for bar in range(bars):
        level = 0.8 if bar >= loud_from_bar else 0.05
        for steps, sound in ((kicks, kick), (snares, snare)):
            for step in steps:
                at = int(((bar * 4 + offset_beats) * BEAT + step * BEAT / 4) * RATE)
                audio[at:at + len(sound)] += level * sound
    return audio


@pytest.mark.parametrize("offset", [0, 1, 2, 3])
def test_finds_beat_one_at_every_position(offset):
    drums = two_step(48, offset)
    beats = np.arange(4 * 49) * BEAT
    result = score_positions(drums, np.zeros_like(drums), RATE, beats)
    assert result["best"] == offset
    assert result["confidence"] == "high"


def test_ambiguous_drums_are_not_called_high_confidence():
    # Kick on 1 and 3, snare on 2 and 4, no section change: beats 1 and 3 are identical.
    drums = two_step(48, 0, loud_from_bar=0, kicks=(0, 8))
    beats = np.arange(4 * 49) * BEAT
    result = score_positions(drums, np.zeros_like(drums), RATE, beats)
    assert result["confidence"] != "high"
    assert {result["best"], result["runner_up"]} == {0, 2}


def test_phrase_origin_from_section_changes():
    changes = [{"beat": 4 * b + 1, "change_db": 10.0, "position": 1} for b in (19, 35, 67)]
    assert phrase_origin(changes, 1) == (3, 1.0)


def test_kick_offset_is_measured():
    drums = two_step(40, 0, loud_from_bar=0)
    late = np.concatenate([np.zeros(int(0.012 * RATE)), drums])
    grid = np.arange(40) * BAR
    difference = kick_offset_s(late, RATE, grid)[0] - kick_offset_s(drums, RATE, grid)[0]
    assert difference == pytest.approx(0.012, abs=0.001)


def test_drop_needs_bass_and_drums_arriving_together():
    drums = [False] * 16 + [True] * 32
    assert find_drops([False] * 16 + [True] * 32, drums, 0) == [16]
    assert find_drops([False] * 48, drums, 0) == []


# ------------------------------------------------------------- plan and rules

def fake_analysis(track_id, drops=(48,), bars=160):
    bass = [False] * bars
    for d in drops:
        bass[d:d + 32] = [True] * 32
    return {"track_id": track_id, "downbeats": [round(i * BAR, 6) for i in range(bars + 1)],
            "bass_active": bass, "vocal_active": [True] * bars, "phrase_origin_bar": 0,
            "drops_bar": list(drops), "manual_shift": 0, "beat_one": {"confidence": "high"}}


@pytest.fixture
def case():
    """A valid 32-bar plan and the analyses it was made from."""
    analyses = {"a": fake_analysis("a", (64, 96)), "b": fake_analysis("b", (48,))}

    def side(track_id, cue):
        return {"track_id": track_id, "wav": f"{track_id}.wav", "bpm": 174.0,
                "bar_seconds": BAR, "tempo_method": "steady_grid_repair", "key": None,
                "cue_s": analyses[track_id]["downbeats"][cue], "cue_downbeat_index": cue,
                "vocal_active_bars": [True] * 32, "level_gain": 1.0, "lufs": -5.0}

    plan = {"schema_version": SCHEMA_VERSION, "planner": "dnb_baseline", "fallback": False,
            "rationale": "test", "pair": "a_to_b",
            "outgoing": side("a", 96), "incoming": side("b", 16),
            "transition": {"length_bars": 32, "lead_in_bars": 48, "lead_out_bars": 32,
                           "bar_seconds": BAR, "length_seconds": 32 * BAR,
                           "tempo_gap_pct": 0.0},
            "gains": dnb_envelopes(32)}
    plan["incoming"]["time_stretch_ratio"] = 1.0
    return plan, analyses


def test_the_baseline_shape_is_valid(case):
    errors, warnings = validate_dnb(*case)
    assert errors == []
    assert any("Thin low end: b" in w for w in warnings)


def test_rejects_start_off_the_phrase_line(case):
    plan, analyses = case
    plan["outgoing"]["cue_downbeat_index"] = 97
    plan["outgoing"]["cue_s"] = analyses["a"]["downbeats"][97]
    assert any("phrase line" in e for e in validate_dnb(plan, analyses)[0])


def test_rejects_a_double_drop(case):
    plan, analyses = case
    plan["incoming"]["cue_downbeat_index"] = 32  # b now drops at transition bar 16
    plan["incoming"]["cue_s"] = analyses["b"]["downbeats"][32]
    assert any("Double drop" in e for e in validate_dnb(plan, analyses)[0])


@pytest.mark.parametrize("level", [1.0, 0.1])
def test_rejects_two_basslines_even_when_one_is_quiet(case, level):
    plan, analyses = case
    plan["gains"]["incoming"]["bass"] = [[0, level], [32, 1.0]]
    assert any("bass stems" in e for e in validate_dnb(plan, analyses)[0])


def test_rejects_overlapping_vocals_and_house_tempo(case):
    plan, analyses = case
    plan["gains"]["incoming"]["vocals"] = [[0, 1.0], [32, 1.0]]
    plan["outgoing"]["bpm"] = plan["incoming"]["bpm"] = 125.0
    errors = " ".join(validate_dnb(plan, analyses)[0])
    assert "vocals are audible" in errors and "125.00 BPM" in errors


def test_warns_when_beat_one_is_uncertain(case):
    plan, analyses = case
    analyses = copy.deepcopy(analyses)
    analyses["b"]["beat_one"]["confidence"] = "low"
    assert any("Beat 1 of b" in w for w in validate_dnb(plan, analyses)[1])


def test_cues_put_the_drop_at_the_end_of_the_transition(case):
    _, analyses = case
    assert choose_cues(analyses["a"], analyses["b"], 32, 48, 32, 16) == (112, 16)
    with pytest.raises(ValueError, match="no drop"):
        choose_cues(analyses["a"], fake_analysis("c", (16,)), 32, 48, 32, 16)


# ------------------------------------------------------------- separation from house

def test_house_rules_are_unchanged():
    assert (config.RULES["bpm_min"], config.RULES["bpm_max"]) == (120, 128)
    assert (RULES["bpm_min"], RULES["bpm_max"]) == (170.0, 178.0)
    assert PROFILE["status"] == "provisional"


def test_csv_shift_is_checked(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("track_id,wav,artist,title,beat1_shift\nx,x.wav,A,B,4\n")
    with pytest.raises(ValueError, match="beat1_shift"):
        read_tracks(path)


def test_script_refuses_to_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "make_dnb_mix", config.ROOT / "scripts" / "make_dnb_mix.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    existing = tmp_path / "mix.wav"
    existing.write_bytes(b"keep me")
    with pytest.raises(SystemExit, match="Not overwriting"):
        script.refuse_overwrite([existing])
    assert existing.read_bytes() == b"keep me"


# ------------------------------------------------- songs that are steady only in part

def intro_counted_one_beat_late(bars=20):
    """D&B 4's problem: the tracker's beat 1 moves by one beat after the intro."""
    truth = true_downbeats()
    return truth, np.concatenate([truth[:bars] + BEAT, truth[bars:]])


def test_a_bad_intro_is_cut_off_and_the_rest_is_kept():
    truth, detected = intro_counted_one_beat_late()
    grid = repair_grid(detected, truth[-1] + BAR)
    assert grid["beats"][0] == pytest.approx(truth[20], abs=0.005)
    assert grid["beats"][-1] > truth[-1] - 0.005
    assert grid["report"]["fit_fraction"] == 1.0
    assert grid["report"]["whole_song_fit_fraction"] == pytest.approx(120 / 140, abs=0.001)
    ones = downbeats_from_beats(grid["beats"], grid["first_beat_position"])
    assert np.allclose(ones[:120], truth[20:], atol=0.005)


def test_a_bad_ending_is_cut_off():
    truth = true_downbeats()
    detected = np.concatenate([truth[:115], truth[115:] + BEAT])
    grid = repair_grid(detected, truth[-1] + BAR)
    assert grid["beats"][-1] == pytest.approx(truth[114], abs=0.005)


def test_a_song_with_too_little_steady_music_is_still_rejected():
    truth, detected = intro_counted_one_beat_late(bars=60)
    with pytest.raises(GridRejected, match="in a row"):
        repair_grid(detected, truth[-1] + BAR)


def test_a_fully_steady_song_is_not_cut():
    truth = true_downbeats()
    grid = repair_grid(truth, 200.0)
    assert grid["beats"][0] < BEAT and grid["report"]["usable_fraction"] == 1.0


def test_a_marked_phrase_start_keeps_the_whole_song_on_the_steady_grid():
    truth, detected = intro_counted_one_beat_late()
    grid = repair_grid(detected, truth[-1] + BAR, keep_whole=True)
    ones = downbeats_from_beats(grid["beats"], grid["first_beat_position"])
    assert np.allclose(ones[:140], truth, atol=0.005)
    # The evidence is still reported for the whole song.
    assert grid["report"]["fit_fraction"] == pytest.approx(120 / 140, abs=0.001)


def test_a_marked_phrase_start_does_not_rescue_an_unsteady_song():
    times = np.sort(np.random.default_rng(0).uniform(0, 200, 140))
    with pytest.raises(GridRejected):
        repair_grid(times, 200.0, keep_whole=True)


def test_a_marked_phrase_start_must_be_on_beat_one():
    downbeats = true_downbeats(20)
    assert bar_at(downbeats, downbeats[5] + 0.02, "x") == 5
    with pytest.raises(ValueError, match="nearest bar"):
        bar_at(downbeats, downbeats[5] + BEAT, "x")


def test_phrase_start_is_read_from_the_list_and_is_optional(tmp_path):
    path = tmp_path / "tracks.csv"
    path.write_text("track_id,wav,artist,title,beat1_shift,beat1_confirmed,phrase_start_s\n"
                    "a,a.wav,X,One,0,,0.08\nb,b.wav,X,Two,0,,\n")
    tracks = read_tracks(path)
    assert tracks["a"]["phrase_start_s"] == 0.08 and tracks["b"]["phrase_start_s"] is None


def test_drops_are_found_off_the_phrase_lines_too():
    bass = drums = [False] * 9 + [True] * 32 + [False] * 16 + [True] * 32
    assert find_drops(bass, drums, 0) == []
    assert drops_on_any_bar(bass, drums) == [9, 57]
    assert drops_on_any_bar([True] * 80, [True] * 80) == []  # nothing arrives

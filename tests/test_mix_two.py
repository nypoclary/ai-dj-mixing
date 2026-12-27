"""Tests for scripts/mix_two.py. The songs and the analyses are synthetic."""
import os
import csv
import json
import sys
import types

import numpy as np
import pytest

from djmix import config
from djmix.audio_io import save_wav
from djmix.clicks import make_clicks
from djmix.dnb import planner
from djmix.dnb.grid_repair import GridRejected
from djmix.dnb.profile import read_tracks
from djmix.webapp.data import Paths

sys.path.insert(0, str(config.ROOT / "scripts"))
import mix_two  # noqa: E402

BAR = 240.0 / 174.0
HEADER = "track_id,wav,artist,title,beat1_shift,beat1_confirmed,phrase_start_s\n"


def analysis(track_id, high, drops, bars=160, **changes):
    active = [any(a <= i < b for a, b in high) for i in range(bars)]
    result = {"track_id": track_id, "bpm": 174.0, "duration_s": bars * BAR + 1,
              "downbeats": [i * BAR for i in range(bars + 1)], "bass_active": active,
              "drums_active": list(active), "vocal_active": [False] * bars,
              "phrase_origin_bar": 0, "phrase_support": 0.5, "drops_bar": list(drops),
              "manual_shift": 0, "phrase_start_s": None, "beat_one_position_used": 0,
              "kick_offset_ms": 0.0, "beat_one": {"confidence": "high"},
              "grid_report": {"usable_fraction": 1.0, "usable_s": [0.0, bars * BAR]}}
    return {**result, **changes}


GOOD = [(48, 80), (112, 144)], (48, 112)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An empty project: dnb1 is in the list, song.wav and other.wav are new."""
    wavs = tmp_path / "wav"
    wavs.mkdir()
    monkeypatch.setattr(config, "TRACKS_WAV_DIR", wavs)
    monkeypatch.setattr(config, "ROOT", tmp_path)  # plans store paths inside the project
    for name in ("old", "song", "other"):
        save_wav(wavs / f"{name}.wav", np.zeros((44100, 2), np.float32), 44100)
    paths = Paths(*(tmp_path / n for n in ("t.csv", "rolling", "llm", "mixes", "qa", "cache",
                                          "uploads")))
    paths.tracks_csv.write_text(HEADER + "dnb1,old.wav,A,Old,0,yes,\n")
    monkeypatch.setattr(mix_two, "steady_grid", lambda *a: None)
    monkeypatch.setattr(mix_two, "play", lambda path: None)
    monkeypatch.setattr(planner, "integrated_lufs", lambda *a: -5.0)
    monkeypatch.setattr(mix_two.make_dnb_mix, "stem_regions_from_cache", lambda ids: {})
    monkeypatch.setattr(mix_two.make_dnb_mix, "check_spans_against_stems", lambda *a: [])
    # No rendering: just leave files where the real steps leave theirs.
    calls = []

    def fake_render(plan, analyses, warnings, *files):
        calls.append("baseline")
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(plan))
        return {"duration_s": 150.0}, {"verdict": "PASS"}

    def fake_naive(plan_path, mixes_dir, qa_dir):
        assert (mixes_dir, qa_dir) == (paths.mixes, paths.qa)  # never the real project
        calls.append("naive")
        pair = plan_path.name.split("_dnb_")[0]
        paths.mix(pair, "naive").write_text("mix")
        paths.report(pair, "naive").write_text("{}")
    monkeypatch.setattr(mix_two.make_dnb_mix, "render_and_check", fake_render)
    monkeypatch.setattr(mix_two.render_dnb_naive, "render_pair", fake_naive)
    return types.SimpleNamespace(paths=paths, wavs=wavs, calls=calls, patch=monkeypatch.setattr)


def use(project, analyses):
    """Answer every analysis from a dict {track ID: analysis}."""
    project.patch(mix_two, "track_analysis", lambda paths, t, shift, mark=None: {
        **analyses[t], "manual_shift": shift, "phrase_start_s": mark})


def rows(project):
    with project.paths.tracks_csv.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def never(question):
    raise AssertionError("it should not ask")


# ---------------------------------------------------------------- the whole command

def test_two_new_songs_are_registered_mixed_and_shown(project):
    use(project, {t: analysis(t, *GOOD) for t in ("dnb2", "dnb3")})
    shown = []
    project.patch(mix_two, "open_player", shown.append)
    files = [str(project.wavs / n) for n in ("song.wav", "other.wav")]
    mix_two.main([*files, "--yes"], project.paths, never)
    assert [(r["track_id"], r["title"], r["artist"]) for r in rows(project)] == [
        ("dnb1", "Old", "A"), ("dnb2", "song", "Unknown artist"),
        ("dnb3", "other", "Unknown artist")]
    assert rows(project)[0]["beat1_confirmed"] == "yes" and not rows(project)[1]["beat1_confirmed"]
    assert project.calls == ["baseline", "naive"] and shown == ["dnb2_to_dnb3"]

    # The second run finds everything, asks nothing and makes nothing.
    mix_two.main(files, project.paths, never)
    assert project.calls == ["baseline", "naive"] and len(rows(project)) == 3


def test_the_artist_comes_from_the_file_name(project):
    name = "Dimension - DJ Turn It Up.wav"
    save_wav(project.wavs / name, np.zeros((44100, 2), np.float32), 44100)
    mix_two.register(["dnb1", str(project.wavs / name)], project.paths.tracks_csv)
    assert (rows(project)[1]["artist"], rows(project)[1]["title"]) == ("Dimension",
                                                                       "DJ Turn It Up")


def test_a_file_in_the_list_keeps_its_id(project):
    ids = mix_two.register([str(project.wavs / "old.wav"), str(project.wavs / "song.wav")],
                           project.paths.tracks_csv)
    assert ids == ["dnb1", "dnb2"]


# ---------------------------------------------------------------- songs that cannot be used

def test_a_song_without_a_steady_beat_is_refused_and_not_listed(project):
    def reject(*args):
        raise GridRejected("only 33% fit")
    project.patch(mix_two, "steady_grid", reject)
    project.patch(mix_two, "get_beats", lambda *a, **k: ([], np.arange(50) * 240 / 124))
    with pytest.raises(SystemExit, match="170 to 178 BPM.*hears about 124 BPM"):
        mix_two.main(["dnb1", str(project.wavs / "song.wav")], project.paths, never)
    assert len(rows(project)) == 1


@pytest.mark.parametrize("names, reason", [
    (("dnb1", "dnb1"), "same song"), (("dnb1", "dnb9"), "not a file")])
def test_wrong_names_are_refused(project, names, reason):
    with pytest.raises(SystemExit, match=reason):
        mix_two.main(list(names), project.paths, never)


def test_another_song_with_the_same_name_is_refused(project, tmp_path):
    same_name = tmp_path / "old.wav"
    save_wav(same_name, np.zeros((3 * 44100, 2), np.float32), 44100)
    project.patch(mix_two, "source_duration", lambda path: 3.0)
    with pytest.raises(mix_two.Stop, match="Rename one"):
        mix_two.to_wav(same_name)


def test_when_only_the_other_order_works_it_says_so(project):
    use(project, {"dnb1": analysis("dnb1", *GOOD),
                  "dnb2": analysis("dnb2", [(48, 62), (112, 126)], (48, 112))})
    with pytest.raises(SystemExit) as stop:
        mix_two.main([str(project.wavs / "song.wav"), "dnb1", "--yes"], project.paths, never)
    assert "no high section" in str(stop.value)
    assert "mix_two.py dnb1 dnb2" in str(stop.value)
    assert project.calls == []


def test_a_low_end_gap_is_mixed_and_recorded(project, capsys):
    use(project, {"dnb1": analysis("dnb1", *GOOD),
                  "dnb2": analysis("dnb2", [(48, 63), (67, 80), (112, 144)], (48, 112))})
    mix_two.main(["dnb1", str(project.wavs / "song.wav"), "--yes", "--no-player"],
                 project.paths, never)
    assert "RULE BROKEN" in capsys.readouterr().out
    plan = json.loads(project.paths.plan("dnb1_to_dnb2", "baseline").read_text())
    assert "Low-end gap" in plan["accepted_rule_breaks"][0]


# ---------------------------------------------------------------- never overwriting

def test_a_different_saved_plan_is_kept(project):
    use(project, {t: analysis(t, *GOOD) for t in ("dnb1", "dnb2")})
    command = ["dnb1", str(project.wavs / "song.wav"), "--yes", "--no-player"]
    mix_two.main(command, project.paths, never)
    path = project.paths.plan("dnb1_to_dnb2", "baseline")
    path.write_text('{"other": "plan"}')
    with pytest.raises(SystemExit, match="other settings"):
        mix_two.main(command, project.paths, never)
    assert path.read_text() == '{"other": "plan"}' and project.calls == ["baseline", "naive"]


def test_an_unfinished_mix_is_reported_and_kept(project):
    use(project, {t: analysis(t, *GOOD) for t in ("dnb1", "dnb2")})
    mix = project.paths.mix("dnb1_to_dnb2", "baseline")
    mix.parent.mkdir()
    mix.write_text("half")
    with pytest.raises(SystemExit, match="unfinished"):
        mix_two.main(["dnb1", str(project.wavs / "song.wav"), "--yes"], project.paths, never)
    assert mix.read_text() == "half"


# ---------------------------------------------------------------- listening and correcting

@pytest.mark.parametrize("text, seconds", [("65.3", 65.3), ("1:05.3", 65.3), (" 0:44 ", 44.0)])
def test_times(text, seconds):
    assert mix_two.parse_time(text) == pytest.approx(seconds)
    assert mix_two.parse_time(mix_two.clock(seconds)) == pytest.approx(seconds)


@pytest.mark.parametrize("text", ["yes", "1:75", "-3", "nan", "1:2:3"])
def test_things_that_are_not_times(text):
    with pytest.raises(ValueError):
        mix_two.parse_time(text)


def test_a_typed_time_moves_the_phrases_and_is_saved(project):
    use(project, {t: analysis(t, *GOOD) for t in ("dnb1", "dnb2")})
    ids = mix_two.register(["dnb1", str(project.wavs / "song.wav")], project.paths.tracks_csv)
    answers = iter(["what?", "9999", str(4 * BAR + BAR / 4 + 0.05), ""])
    start = mix_two.analyze(project.paths, ids[1], read_tracks(project.paths.tracks_csv))
    final = mix_two.confirm_by_ear(project.paths, "dnb2", start, "song", lambda q: next(answers))
    # 5 hundredths late still means the beat nearby: one beat after bar 4.
    row = rows(project)[1]
    assert (row["beat1_shift"], row["phrase_start_s"]) == ("1", str(round(4.25 * BAR, 2)))
    assert final["phrase_start_s"] == round(4.25 * BAR, 2) and final["manual_shift"] == 1
    assert len(list((project.paths.qa / "clicks").glob("dnb2_*.wav"))) == 2
    assert rows(project)[0]["title"] == "Old"


def test_the_next_shift_is_tried_when_beat_one_moved(project):
    tried = []

    def track_analysis(paths, t, shift, mark):
        tried.append(shift)
        if shift != 2:
            raise ValueError("dnb1: phrase_start_s 1 is not on beat 1 of a bar.")
        return "found"
    project.patch(mix_two, "track_analysis", track_analysis)
    found = mix_two.with_phrase_at(project.paths, "dnb1", analysis("dnb1", *GOOD), 4 * BAR)
    assert tried == [0, 1, 2] and found[:2] == ("found", 2)


@pytest.mark.parametrize("reply, reason", [("q", "Stopped"), (EOFError, "Nobody answered")])
def test_stopping_at_the_question_makes_no_mix(project, reply, reason):
    use(project, {t: analysis(t, *GOOD) for t in ("dnb1", "dnb2")})

    def ask(question):
        if reply is EOFError:
            raise EOFError
        return reply
    with pytest.raises(SystemExit, match=reason):
        mix_two.main(["dnb1", str(project.wavs / "song.wav")], project.paths, ask)
    assert project.calls == []


def test_doubts_are_only_named_when_measured():
    assert mix_two.doubts(analysis("a", *GOOD)) == []
    unsure = analysis("a", [], (), beat_one={"confidence": "low"},
                      grid_report={"usable_fraction": 0.8, "usable_s": [27.0, 178.0]})
    assert [r.split()[0] for r in mix_two.doubts(unsure)] == ["beat", "the", "no"]


def test_the_phrase_beep_is_longer_than_a_click():
    rate = 22050
    plain = make_clicks([0.0, 1.0], [0.0], rate, 2 * rate)
    beep = make_clicks([0.0, 1.0], [0.0], rate, 2 * rate, phrases=[0.0])
    late = slice(int(0.15 * rate), int(0.3 * rate))
    assert np.abs(plain[late]).max() < 1e-3 < 0.01 < np.abs(beep[late]).max()


# ---------------------------------------------------------------- the player

def test_a_running_player_is_reused_and_a_strange_program_is_skipped(monkeypatch):
    opened, started = [], []
    monkeypatch.setattr(mix_two.webbrowser, "open", opened.append)
    monkeypatch.setattr(mix_two.run_app, "needs_build", lambda: False)
    monkeypatch.setattr(mix_two.run_app, "main", started.append)
    monkeypatch.setattr(mix_two, "player_has", lambda port, pair: True)
    mix_two.open_player("a_to_b", 8010)
    assert opened == ["http://127.0.0.1:8010/?pair=a_to_b"] and started == []

    import socket
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        monkeypatch.setattr(mix_two, "player_has", lambda port, pair: False)
        mix_two.open_player("a_to_b", port)
    assert int(started[0][1]) > port and started[0][2:] == ["--pair", "a_to_b"]


def test_the_note_of_a_failed_llm_run_does_not_make_a_song_used(project):
    project.paths.llm_plans.mkdir(parents=True, exist_ok=True)
    (project.paths.llm_plans / "dnb5_to_dnb6_dnb_llm_FALLBACK1.json").write_text("{}")
    assert not mix_two.is_used(project.paths, "dnb5")
    (project.paths.llm_plans / "dnb5_to_dnb6_dnb_llm.json").write_text("{}")
    assert mix_two.is_used(project.paths, "dnb5") and mix_two.is_used(project.paths, "dnb6")


def test_the_app_uses_the_key_in_env_and_not_an_old_one_in_windows(monkeypatch, tmp_path):
    import uvicorn

    run_app, seen = mix_two.run_app, []
    (tmp_path / ".env").write_text("OPENAI_API_KEY=from-the-project\n")
    monkeypatch.setattr(run_app, "ROOT", tmp_path)
    monkeypatch.setattr(run_app, "needs_build", lambda: False)
    monkeypatch.setenv("OPENAI_API_KEY", "old-one-in-windows")
    monkeypatch.setattr(uvicorn, "run",
                        lambda *a, **k: seen.append(os.environ["OPENAI_API_KEY"]))
    run_app.main(["--no-browser", "--port", "8019"])
    assert seen == ["from-the-project"]

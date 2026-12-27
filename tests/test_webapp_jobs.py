"""Tests for dropping two songs on the page (djmix.webapp.jobs). Nothing is separated."""
import asyncio
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from djmix.audio_io import save_wav
from djmix.dnb.grid_repair import GridRejected
from djmix.webapp import jobs
from djmix.webapp.server import create_app
from test_mix_two import BAR, GOOD, analysis, project, rows, use  # noqa: F401 (a fixture)

HOME = {"origin": "http://127.0.0.1"}


@pytest.fixture
def page(project, tmp_path):  # noqa: F811
    """The page's side: send(name) uploads a song, wait(status) follows the job."""
    for name in ("pair_detail", "track_peaks", "stem_peaks"):
        project.patch(jobs, name, lambda *a: None)
    # Every upload "converts" to a WAV of the same name, without ffmpeg.
    project.patch(jobs.mix_two, "to_wav", lambda path: project.wavs / f"{path.stem}.wav")
    client = TestClient(create_app(project.paths, dist=tmp_path / "none"),
                        base_url="http://127.0.0.1", headers=HOME)

    def send(name, content=None):
        return client.post("/api/uploads", params={"name": name},
                           content=name.encode() if content is None else content)

    def wait(status):
        for _ in range(500):
            state = client.get("/api/job").json()
            if state["status"] in (status, "failed", "done"):
                break
            time.sleep(0.01)
        assert state["status"] == status, state
        return state

    def mix(first, second, check=False):
        return client.post("/api/job", json={"outgoing": first, "incoming": second,
                                             "check": check})

    def answer(state, action="right", **more):
        return client.post("/api/job/answer", json={
            "question": state["question"]["number"], "action": action, **more})
    page = type("Page", (), dict(client=client, send=staticmethod(send), wait=staticmethod(wait),
                                 mix=staticmethod(mix), answer=staticmethod(answer)))
    return page


def drop_two(page, check=True):
    for name in ("song.mp3", "other.mp3"):
        assert page.send(name).status_code == 200
    assert page.mix("song.mp3", "other.mp3", check).status_code == 200


def test_two_dropped_songs_are_mixed_only_with_each_other(project, page):  # noqa: F811
    use(project, {t: analysis(t, *GOOD) for t in ("dnb1", "dnb2", "dnb3")})
    drop_two(page)
    for title in ("song", "other"):
        state = page.wait("question")
        assert state["question"]["title"] == title
        clicks = page.client.get(f"/api/job/clicks/{state['question']['number']}")
        assert clicks.status_code == 200 and clicks.content[:4] == b"RIFF"
        page.answer(state)
    assert page.wait("done")["pair"] == "dnb2_to_dnb3"
    # dnb1 is an older song in the list. No plan or mix uses it.
    made = [p.name for f in (project.paths.baseline_plans, project.paths.mixes) for p in f.iterdir()]
    assert made and all(name.startswith("dnb2_to_dnb3_") for name in made)
    assert project.calls == ["baseline", "naive"]


def test_pressing_at_the_drop_moves_the_phrases_to_the_nearest_bar(project, page):  # noqa: F811
    use(project, {t: analysis(t, *GOOD) for t in ("dnb2", "dnb3")})
    drop_two(page)
    page.answer(page.wait("question"), "drop", time_s=20 * BAR + 0.4)  # a late press
    state = page.wait("question")
    assert (rows(project)[1]["beat1_shift"], rows(project)[1]["phrase_start_s"]) == (
        "0", str(round(20 * BAR, 2)))
    page.answer(state, "stop")
    assert "No mix was made" in page.wait("failed")["message"] and project.calls == []


def test_a_nudge_moves_everything_by_one_beat():
    found = analysis("a", *GOOD, phrase_origin_bar=3)
    later = jobs.new_phrase_start(found, {"action": "nudge", "beats": 1})
    assert later == pytest.approx(19 * BAR + BAR / 4)


def test_a_question_is_answered_once_and_only_with_sense(project, page):  # noqa: F811
    use(project, {t: analysis(t, *GOOD) for t in ("dnb2", "dnb3")})
    drop_two(page)
    state = page.wait("question")
    assert page.answer(state, "drop", time_s=99999).status_code == 422
    assert page.answer(state, "drop").status_code == 422
    assert page.answer(state, "nudge", beats=7).status_code == 422
    assert page.answer(state, "sing").status_code == 422
    assert page.mix("song.mp3", "other.mp3").status_code == 409  # one mix at a time
    assert page.answer(state).status_code == 200
    assert page.answer(state).status_code == 409
    page.answer(page.wait("question"), "stop")
    page.wait("failed")


def test_the_other_order_is_offered_and_does_not_ask_again(project, page):  # noqa: F811
    use(project, {"dnb2": analysis("dnb2", [(48, 62), (112, 126)], (48, 112)),
                  "dnb3": analysis("dnb3", *GOOD)})
    drop_two(page)
    for _ in range(2):
        page.answer(page.wait("question"))
    state = page.wait("failed")
    assert state["other_order"] is True
    assert "cannot mix song into other" in state["message"] and "dnb" not in state["message"]
    page.mix(state["files"][1], state["files"][0])
    assert page.wait("done")["pair"] == "dnb3_to_dnb2"


def test_a_song_that_cannot_be_used_says_why(project, page):  # noqa: F811
    def reject(*args):
        raise GridRejected("only 33% fit")
    project.patch(jobs.mix_two, "steady_grid", reject)
    project.patch(jobs.mix_two, "get_beats", lambda *a, **k: ([], np.arange(50) * 240 / 124))
    drop_two(page)
    assert "hears about 124 BPM" in page.wait("failed")["message"]
    assert len(rows(project)) == 1


def test_an_unexpected_error_is_shown_and_the_next_mix_can_start(project, page):  # noqa: F811
    def broken(*args):
        raise RuntimeError("out of memory")
    project.patch(jobs.mix_two, "register", broken)
    drop_two(page)
    assert "out of memory" in page.wait("failed")["message"]
    assert page.mix("song.mp3", "other.mp3").status_code == 200


# ---------------------------------------------------------------- uploads

@pytest.mark.parametrize("sent, saved", [
    ("My Song.MP3", "My Song.mp3"), ("..\\..\\evil.mp3", "evil.mp3"),
    ("/etc/a:b?.wav", "ab.wav"), ("\u0e40\u0e1e\u0e25\u0e07.mp3", "\u0e40\u0e1e\u0e25\u0e07.mp3")])
def test_names_are_made_safe(sent, saved):
    assert jobs.clean_name(sent) == saved


@pytest.mark.parametrize("name", ["cover.jpg", "song", ".mp3", "...mp3", "con.mp3", ""])
def test_unusable_names_are_refused(name):
    with pytest.raises(ValueError):
        jobs.clean_name(name)


def test_uploads_never_replace_a_song(project, page):  # noqa: F811
    folder = project.paths.uploads
    assert page.send("a.mp3", b"one").json() == {"name": "a.mp3"}
    assert page.send("a.mp3", b"one").json() == {"name": "a.mp3"}      # the same song again
    assert page.send("a.mp3", b"two").json() == {"name": "a (2).mp3"}  # another song
    assert page.send("b.mp3", b"").status_code == 422
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {"a.mp3": b"one",
                                                                  "a (2).mp3": b"two"}


def test_a_file_that_is_too_big_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_UPLOAD_BYTES", 5)

    async def chunks():
        yield b"123"
        yield b"456"
    with pytest.raises(ValueError, match="too big"):
        asyncio.run(jobs.save_upload(tmp_path, "a.mp3", chunks()))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("origin", ["https://evil.example", "null", ""])
def test_other_websites_cannot_send_songs(project, page, origin):  # noqa: F811
    headers = {"origin": origin}
    assert page.client.post("/api/uploads", params={"name": "a.mp3"}, content=b"x",
                            headers=headers).status_code == 403
    assert page.client.post("/api/job", json={"outgoing": "a.mp3", "incoming": "b.mp3"},
                            headers=headers).status_code == 403
    assert not project.paths.uploads.exists()


def test_a_song_that_was_not_uploaded_is_refused(project, page, tmp_path):  # noqa: F811
    save_wav(tmp_path / "secret.wav", np.zeros((10, 2), np.float32), 44100)
    answer = page.mix("../secret.wav", "../secret.wav")
    assert answer.status_code == 422 and "not uploaded" in answer.json()["detail"]


def test_a_drop_outside_the_steady_part_is_refused_and_asked_again(project, page):  # noqa: F811
    song = analysis("dnb2", *GOOD)
    song["grid_report"] = {"method": "drum_hits", "usable_fraction": 0.5,
                           "usable_s": [song["downbeats"][0], song["downbeats"][-1]]}
    use(project, {"dnb2": song, "dnb3": analysis("dnb3", *GOOD)})
    drop_two(page)
    state = page.wait("question")
    assert state["question"]["steady_s"] == [song["downbeats"][0], song["downbeats"][-2]]
    late = min(song["downbeats"][-1] + 0.01, song["duration_s"] - 0.01)
    refused = page.answer(state, "drop", time_s=late)
    assert refused.status_code == 422 and "only steady from" in refused.json()["detail"]
    assert page.answer(state).status_code == 200  # the question is still open
    assert page.wait("question")["question"]["steady_s"] is None


def test_a_full_disk_starts_nothing(project, page):  # noqa: F811
    project.patch(jobs.shutil, "disk_usage", lambda path: type("Disk", (), {"free": 5e8}))
    for name in ("song.mp3", "other.mp3"):
        page.send(name)
    refused = page.mix("song.mp3", "other.mp3")
    assert refused.status_code == 422 and "0.5 GB is free" in refused.json()["detail"]
    assert page.client.get("/api/job").json()["status"] == "idle"


def test_the_beat_can_be_checked_again_after_a_failure(project, page):  # noqa: F811
    use(project, {"dnb2": analysis("dnb2", [(48, 62), (112, 126)], (48, 112)),
                  "dnb3": analysis("dnb3", [(48, 62), (112, 126)], (48, 112))})
    drop_two(page)
    for _ in range(2):
        page.answer(page.wait("question"))
    assert page.wait("failed")["can_check"] is True
    page.client.post("/api/job", json={"outgoing": "song.mp3", "incoming": "other.mp3",
                                       "check": True})
    for _ in range(2):  # both songs are asked about again
        page.answer(page.wait("question"))
    page.wait("failed")


def test_places_to_listen_to_when_no_drop_was_found(project, page):  # noqa: F811
    song = analysis("dnb2", [(42, 74)], ())  # the phrase guess is wrong, so no drop
    use(project, {"dnb2": song, "dnb3": analysis("dnb3", *GOOD)})
    drop_two(page)
    state = page.wait("question")
    assert state["question"]["drops_s"] == []
    assert state["question"]["suggested_s"] == [pytest.approx(42 * BAR)]
    page.answer(state)
    assert page.wait("question")["question"]["suggested_s"] == []


def test_without_a_check_nothing_is_asked(project, page):  # noqa: F811
    use(project, {t: analysis(t, *GOOD) for t in ("dnb2", "dnb3")})
    drop_two(page, check=False)
    assert page.wait("done")["pair"] == "dnb2_to_dnb3"
    assert rows(project)[1]["phrase_start_s"] == ""


@pytest.mark.parametrize("drops, kept", [((), ""), ((48, 112), "6.97")])
def test_only_a_mark_that_leaves_no_drop_is_forgotten(project, page, drops, kept):  # noqa: F811
    marked = analysis("dnb2", GOOD[0], drops, phrase_start_s=6.97)
    use(project, {"dnb2": marked, "dnb3": analysis("dnb3", *GOOD)})
    project.patch(jobs.mix_two, "analyze", lambda paths, t, tracks:
                  marked if t == "dnb2" else analysis("dnb3", *GOOD))
    project.patch(jobs.mix_two, "track_analysis", lambda *a, **k: analysis("dnb2", *GOOD))
    real = jobs.mix_two.register

    def register(files, songs):
        ids = real(files, songs)
        jobs.mix_two.change_rows(songs, lambda rows: rows[1].update(phrase_start_s="6.97"))
        return ids
    project.patch(jobs.mix_two, "register", register)
    drop_two(page, check=False)
    page.wait("done")
    assert rows(project)[1]["phrase_start_s"] == kept

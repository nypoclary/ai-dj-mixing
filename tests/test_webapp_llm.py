"""Tests for the "Make LLM version" button (djmix.webapp.llm_job).

NO REAL CALL IS EVER MADE: the function that talks to OpenAI is replaced in every test.
"""
import json

import pytest

from djmix.dnb import llm_planner
from djmix.webapp import llm_job
from test_mix_two import GOOD, analysis, project, use  # noqa: F401 (a fixture)
from test_webapp_jobs import page  # noqa: F401 (a fixture)

LEVELS = {s: [-20.0] * 160 for s in ("drums", "bass", "other", "vocals")}
PAIR = "dnb1_to_dnb2"


def choice(**changes):
    """An answer that is valid for two GOOD songs: the bass switches on the drop."""
    numbers = {"outgoing_cue_bar": 48, "incoming_cue_bar": 32, "length_bars": 32,
               "bass_switch_bar": 16, **changes}
    return json.dumps({**numbers, **{reason: "Because." for reason in llm_planner.REASONS}})


@pytest.fixture
def llm(project, page):  # noqa: F811
    """dnb1 and dnb2 are mixed by the baseline. llm.answers are what the stand-in will say."""
    songs = {"dnb1": analysis("dnb1", [(48, 80), (112, 144)], (48, 112), levels_dbfs=LEVELS),
             "dnb2": analysis("dnb2", [(48, 80), (112, 144)], (48, 112), levels_dbfs=LEVELS)}
    use(project, songs)
    project.patch(llm_job, "track_analysis", lambda paths, t, shift, mark=None: {
        **songs[t], "manual_shift": shift, "phrase_start_s": mark})
    for module in (llm_job, llm_planner):
        project.patch(module, "llm_enabled", lambda: True)
    project.patch(llm_job, "model_name", lambda: "gpt-5.6-luna")
    project.patch(llm_job.plan_dnb_llm, "model_name", lambda: "gpt-5.6-luna")
    project.patch(llm_planner, "stem_regions_from_cache", lambda ids: {})
    project.patch(llm_planner, "check_spans_against_stems", lambda *a: [])
    page.answers, page.asked, page.songs = [], [], songs

    def stand_in(prompt, schema, previous=None, client=None):
        page.asked.append(previous)
        return page.answers.pop(0), {"latency_s": 1.0, "input_tokens": 2000,
                                     "output_tokens": 700, "reasoning_tokens": 0,
                                     "estimated_cost_usd": 0.01}
    project.patch(llm_planner, "ask", stand_in)

    # The baseline mix of the pair, made by the normal steps.
    page.send("song.mp3")
    tracks = project.paths.tracks_csv.read_text() + "dnb2,song.wav,B,New,0,,\n"
    project.paths.tracks_csv.write_text(tracks)
    llm_job.mix_two.make_mixes(project.paths, songs, ["dnb1", "dnb2"],
                               llm_job.read_tracks(project.paths.tracks_csv))
    page.price = lambda pair=PAIR: page.client.get(f"/api/llm/{pair}").json()
    page.press = lambda usd, pair=PAIR: page.client.post("/api/llm",
                                                         json={"pair": pair, "max_usd": usd})
    return page


def test_asking_for_the_price_never_calls_the_llm(llm):
    price = llm.price()
    assert price["possible"] and 0 < price["per_try_usd"] < price["most_usd"] < 1
    assert llm.asked == []


def test_one_press_makes_the_llm_mix_and_logs_the_calls(project, llm):  # noqa: F811
    llm.answers[:] = [choice(bass_switch_bar=32), choice()]  # the first one is a double drop
    assert llm.press(llm.price()["most_usd"]).status_code == 200
    state = llm.wait("done")
    assert (state["kind"], state["pair"], state["cost"]) == ("llm", PAIR, "about $0.02")
    assert "passed every rule" in state["detail"]
    plan = json.loads(project.paths.plan(PAIR, "llm").read_text())
    assert plan["planner"] == llm_planner.PLANNER_NAME and plan["llm_attempts"] == 2
    assert project.paths.mix(PAIR, "llm").exists()
    log = (project.paths.qa / "llm_calls.jsonl").read_text().splitlines()
    assert [json.loads(line)["outcome"] for line in log] == ["rejected", "valid"]

    # Pressing again pays nothing.
    assert llm.press(1).status_code == 422 and len(llm.asked) == 2
    assert "already has" in llm.price()["reason"]


def test_four_bad_answers_make_no_mix_and_say_so(project, llm):  # noqa: F811
    llm.answers[:] = [choice(bass_switch_bar=32)] * 9
    llm.press(1)
    state = llm.wait("failed")
    assert "no valid plan in 4 tries" in state["message"] and "dnb" not in state["message"]
    assert state["cost"] == "about $0.04" and len(llm.asked) == 4
    assert not project.paths.plan(PAIR, "llm").exists()
    assert not project.paths.mix(PAIR, "llm").exists()
    assert llm.price()["failed_before"] is True


def test_a_failure_without_a_fallback_plan_is_still_reported(project, llm):  # noqa: F811
    def no_plan(*args, **kwargs):
        raise ValueError("no phrase line")
    project.patch(llm_planner, "make_dnb_plan", no_plan)
    llm.answers[:] = ["junk"] * 4
    llm.press(1)
    assert "no valid plan in 4 tries" in llm.wait("failed")["message"]


def test_a_price_above_the_one_shown_starts_nothing(llm):
    answer = llm.press(0.01)
    assert answer.status_code == 422 and "Nothing was paid" in answer.json()["detail"]
    assert llm.asked == []


def test_a_paid_plan_without_a_mix_is_not_paid_twice(project, llm):  # noqa: F811
    llm.answers[:] = [choice()]
    llm.press(1)
    llm.wait("done")
    for kind in (project.paths.mix, project.paths.report):
        kind(PAIR, "llm").unlink()
    price = llm.price()
    assert price["paid"] and price["possible"] and price["most_usd"] == 0
    assert llm.press(0).status_code == 200
    llm.wait("done")
    assert project.paths.mix(PAIR, "llm").exists() and len(llm.asked) == 1


def test_no_key_means_no_button(project, llm):  # noqa: F811
    project.patch(llm_job, "llm_enabled", lambda: False)
    assert not llm.price()["possible"] and ".env" in llm.price()["reason"]
    assert llm.press(1).status_code == 422 and llm.asked == []


def test_an_unknown_price_means_no_call(project, llm):  # noqa: F811
    project.patch(llm_job.plan_dnb_llm, "model_name", lambda: "some-new-model")
    assert "No price" in llm.price()["reason"]
    assert llm.press(1).status_code == 422 and llm.asked == []


@pytest.mark.parametrize("pair", ["dnb1_to_dnb9", "dnb1_to_dnb1", "nonsense"])
def test_unknown_pairs_are_refused(llm, pair):
    assert llm.client.get(f"/api/llm/{pair}").status_code == 404
    assert llm.press(1, pair).status_code == 404


def test_other_websites_cannot_spend_money(llm):
    answer = llm.client.post("/api/llm", json={"pair": PAIR, "max_usd": 1},
                             headers={"origin": "https://evil.example"})
    assert answer.status_code == 403 and llm.asked == []


def test_a_song_whose_beat_was_never_checked_is_refused(project, llm):  # noqa: F811
    with project.paths.tracks_csv.open("a") as f:
        f.write("dnb3,other.wav,C,Unheard,0,,\n")
    llm.songs["dnb3"] = {**llm.songs["dnb2"], "track_id": "dnb3"}
    answer = llm.press(1, "dnb1_to_dnb3")
    assert answer.status_code == 422 and "Check the beat" in answer.json()["detail"]
    assert llm.asked == []


def test_the_llm_is_offered_when_the_baseline_finds_no_place(project, llm):  # noqa: F811
    short = analysis("dnb3", [(48, 62), (112, 126)], (48, 112), levels_dbfs=LEVELS)
    llm.songs["dnb3"] = short
    llm.send("other.mp3")
    llm.mix("other.mp3", "song.mp3")
    state = llm.wait("failed")
    assert state["llm_pair"] == "dnb3_to_dnb2" and llm.price("dnb3_to_dnb2")["possible"]


def test_a_correction_in_the_baseline_plan_is_used_for_the_llm(project, llm):  # noqa: F811
    path = project.paths.plan(PAIR, "baseline")
    plan = json.loads(path.read_text())
    plan["incoming"].update(beat_one_manual_shift=1, phrase_start_s=44.2)
    path.write_text(json.dumps(plan))
    *_, analyses = llm_job.load_pair(project.paths, PAIR)
    assert (analyses["dnb2"]["manual_shift"], analyses["dnb2"]["phrase_start_s"]) == (1, 44.2)


def test_the_list_can_say_why_a_baseline_is_missing(project, llm):  # noqa: F811
    ask = lambda pair: llm.client.get(f"/api/pairs/{pair}/baseline-problem")
    assert ask(PAIR).json() is None  # it has one
    with project.paths.tracks_csv.open("a") as f:
        f.write("dnb3,other.wav,C,Short,0,,\n")
    llm.songs["dnb3"] = analysis("dnb3", [(48, 62), (112, 126)], (48, 112), levels_dbfs=LEVELS)
    text = ask("dnb3_to_dnb2").json()
    assert "C - Short has no high section" in text and "dnb" not in text
    assert "not made yet" in ask("dnb2_to_dnb1").json()  # possible, only not rendered
    assert ask("dnb1_to_dnb9").status_code == 404


def test_a_refused_key_says_what_to_do_and_costs_nothing(project, llm):  # noqa: F811
    class AuthenticationError(Exception):
        status_code = 401

    def refuse(*args, **kwargs):
        raise AuthenticationError("Incorrect API key provided: sk-secret")
    project.patch(llm_planner, "ask", refuse)
    llm.press(1)
    state = llm.wait("failed")
    assert "did not accept your API key" in state["message"] and ".env" in state["message"]
    assert state["cost"] == "nothing" and "secret" not in json.dumps(state)
    # No note of a failed plan is left, and the pair is not called hopeless.
    assert not list(project.paths.llm_plans.glob("*FALLBACK*"))
    assert llm.price()["failed_before"] is False


def test_no_connection_is_not_blamed_on_the_songs(project, llm):  # noqa: F811
    def timeout(*args, **kwargs):
        raise TimeoutError
    project.patch(llm_planner, "ask", timeout)
    llm.press(1)
    state = llm.wait("failed")
    assert "gave no answer in 4 tries" in state["message"] and "unknown cost" in state["cost"]


# ---------------------------------------------------------------- as part of "Mix them"

def mix_with_llm(llm, project, first="song.mp3", second="other.mp3", usd=0.35):
    """Mix dnb2 and the new song dnb3 with the LLM switched on."""
    llm.songs["dnb3"] = llm.songs.get("dnb3") or {**llm.songs["dnb1"], "track_id": "dnb3"}
    llm.send("other.mp3")
    return llm.client.post("/api/job", json={"outgoing": first, "incoming": second,
                                             "llm_max_usd": usd})


def test_mix_them_also_makes_the_llm_version(project, llm):  # noqa: F811
    llm.answers[:] = [choice()]
    assert mix_with_llm(llm, project).status_code == 200
    state = llm.wait("done")
    assert (state["pair"], state["llm_made"], state["cost"]) == ("dnb2_to_dnb3", True,
                                                                  "about $0.01")
    for version in ("naive", "baseline", "llm"):
        assert project.paths.mix("dnb2_to_dnb3", version).exists()
    # The same songs again: everything exists, so nothing is asked or paid.
    mix_with_llm(llm, project)
    assert "cost" not in llm.wait("done") and len(llm.asked) == 1


def test_switched_off_means_no_call(project, llm):  # noqa: F811
    mix_with_llm(llm, project, usd=0)
    assert "llm_made" not in llm.wait("done") and llm.asked == []


def test_a_failed_llm_keeps_the_other_mixes_and_is_not_paid_again(project, llm):  # noqa: F811
    llm.answers[:] = [choice(bass_switch_bar=32)] * 4
    mix_with_llm(llm, project)
    state = llm.wait("done")
    assert "no valid plan in 4 tries" in state["llm_problem"]
    assert llm.price("dnb2_to_dnb3")["last_problem"] == state["llm_problem"]
    assert project.paths.mix("dnb2_to_dnb3", "baseline").exists()
    mix_with_llm(llm, project)
    assert "not asked and paid again" in llm.wait("done")["llm_problem"] and len(llm.asked) == 4


def test_a_price_above_the_limit_means_no_call(project, llm):  # noqa: F811
    mix_with_llm(llm, project, usd=0.05)
    assert "Your limit is $0.05" in llm.wait("done")["llm_problem"] and llm.asked == []


def test_the_llm_may_succeed_where_the_baseline_cannot(project, llm):  # noqa: F811
    llm.songs["dnb3"] = analysis("dnb3", [(48, 62), (112, 126)], (48, 112), levels_dbfs=LEVELS)
    llm.answers[:] = [choice(bass_switch_bar=32)] * 4
    mix_with_llm(llm, project, "other.mp3", "song.mp3")
    state = llm.wait("failed")  # here both fail, and the page gets both reasons
    assert "baseline cannot mix" in state["message"] and "4 tries" in state["llm_problem"]

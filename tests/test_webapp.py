"""Tests for the mix player's backend. The audio and plans here are synthetic."""
import json
from urllib.parse import unquote

import numpy as np
import pytest
from fastapi.testclient import TestClient

from djmix.audio_io import save_wav
from djmix.dnb import planner
from djmix.dnb import rolling
from djmix.dnb.planner import dnb_envelopes
from djmix.dnb.profile import RULES
from djmix.dnb.validate_dnb import validate_dnb
from djmix.plan import gain_at
from djmix.webapp import data
from djmix.webapp.server import create_app

BAR = 240.0 / 174.0
RATE = 8000
START = {"a": 0.25, "b": 0.10}  # time of bar 0 in each made-up track


def fake_analysis(track_id, wav=None, shift=0, phrase_start_s=None):
    bars = 64
    bass = [16 <= b < 32 or b >= 40 for b in range(bars)]
    return {
        "track_id": track_id, "duration_s": 90.0, "bpm": 174.0, "manual_shift": shift,
        "grid_report": {"fit_fraction": 0.9, "bars_filled_in": 3,
                        "duplicates_or_strays_removed": 2,
                        "usable_fraction": 1.0, "usable_s": [0.0, 90.0]},
        "beat_one": {"confidence": "high"}, "phrase_origin_bar": 0,
        "downbeats": [START[track_id] + b * BAR for b in range(bars + 1)],
        "bass_active": bass, "drums_active": bass, "vocal_active": [False] * bars,
        "levels_dbfs": {s: [-20.0] * bars for s in ("drums", "bass", "other", "vocals")},
        "drops_bar": [16],
    }


def make_plan(out_bar=16, ratio=1.0, length=16):
    side = lambda t, bar: {"track_id": t, "wav": f"{t}.wav", "bpm": 174.0,
                           "cue_s": START[t] + bar * BAR, "cue_downbeat_index": bar,
                           "beat_one_manual_shift": 0, "level_gain": 0.9}
    return {"schema_version": "1", "pair": "a_to_b", "planner": "dnb_baseline",
            "outgoing": side("a", out_bar),
            "incoming": {**side("b", 0), "time_stretch_ratio": ratio},
            "transition": {"length_bars": length, "lead_in_bars": 8, "lead_out_bars": 8,
                           "bass_swap_bar": length - 8, "bar_seconds": BAR},
            "gains": dnb_envelopes(length)}


def noise(seconds, level):
    samples = np.random.default_rng(0).normal(0, level, int(seconds * RATE))
    return np.column_stack([samples, samples]).astype(np.float32)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A small project with one pair: naive, baseline and an LLM version with a later cue."""
    paths = data.Paths(tmp_path / "tracks.csv", tmp_path / "base", tmp_path / "llm",
                       tmp_path / "mixes", tmp_path / "qa", tmp_path / "cache",
                       tmp_path / "uploads")
    for folder in (paths.baseline_plans, paths.llm_plans, paths.mixes, paths.qa):
        folder.mkdir()
    for t in "ab":
        save_wav(tmp_path / f"{t}.wav", noise(90, 0.1), RATE)
    paths.tracks_csv.write_text(
        "track_id,wav,artist,title,beat1_shift,beat1_confirmed\n"
        f"a,{tmp_path / 'a.wav'},X,One,0,\nb,{tmp_path / 'b.wav'},X,Two,0,yes\n")
    paths.plan("a_to_b", "baseline").write_text(json.dumps(make_plan()))
    paths.plan("a_to_b", "llm").write_text(json.dumps(make_plan(out_bar=18)))
    (paths.llm_plans / "a_to_b_dnb_llm_FALLBACK1.json").write_text("{}")
    for version, level in (("naive", 0.2), ("baseline", 0.1), ("llm", 0.05)):
        save_wav(paths.mix("a_to_b", version), noise(32 * BAR, level), RATE)

    calls = []
    monkeypatch.setattr(data, "analyze_track",
                        lambda *a: calls.append(a) or fake_analysis(*a))
    monkeypatch.setattr(data, "estimate_key", lambda wav: {
        "name": "F minor", "camelot": "4A", "runner_up": "F major", "confidence": 0.1})
    paths.__dict__["calls"] = calls
    return paths


def test_pairs_come_from_the_files_and_fallbacks_are_ignored(project):
    pairs = data.list_pairs(project)
    assert [p["id"] for p in pairs] == ["a_to_b"]
    assert pairs[0]["versions"] == ["naive", "baseline", "llm"]
    assert pairs[0]["outgoing"]["title"] == "X - One"


def test_a_missing_mix_is_reported_not_invented(project):
    project.mix("a_to_b", "llm").unlink()
    detail = data.pair_detail(project, "a_to_b")
    assert "llm" not in detail["versions"]
    assert detail["missing"] == {"llm": "No saved mix file."}


def test_versions_are_lined_up_by_the_outgoing_track(project):
    versions = data.pair_detail(project, "a_to_b")["versions"]
    assert versions["baseline"]["timeline_start_s"] == 0
    # The LLM plan leaves two bars later, so its file starts two bars later.
    assert versions["llm"]["timeline_start_s"] == pytest.approx(2 * BAR, abs=1e-3)
    for v in versions.values():
        cue = v["outgoing_start_s"] + v["transition"]["start_s"]
        assert (cue - START["a"]) / BAR == pytest.approx(round((cue - START["a"]) / BAR),
                                                         abs=1e-3)


@pytest.mark.parametrize("ratio", [1.0, 1.04])
def test_drop_and_bass_switch_times(project, ratio):
    project.plan("a_to_b", "baseline").write_text(json.dumps(make_plan(ratio=ratio)))
    v = data.pair_detail(project, "a_to_b")["versions"]["baseline"]
    assert v["bass_switch"]["mix_s"] == pytest.approx((8 + 8) * BAR, abs=1e-3)
    # Bar 16 of the incoming track, after stretching.
    assert v["drops"][0]["mix_s"] == pytest.approx(8 * BAR + 16 * BAR / ratio, abs=1e-3)


def test_a_drop_on_the_last_beat_is_left_out(project):
    save_wav(project.mix("a_to_b", "baseline"), noise(24 * BAR, 0.1), RATE)
    v = data.pair_detail(project, "a_to_b")["versions"]["baseline"]
    assert v["drops"] == []


def test_loudness_is_matched_by_turning_down_only(project):
    versions = data.pair_detail(project, "a_to_b")["versions"]
    gains = {n: v["match_gain_db"] for n, v in versions.items()}
    assert gains["llm"] == 0
    assert gains["baseline"] == pytest.approx(-6.0, abs=0.3)
    assert gains["naive"] == pytest.approx(-12.0, abs=0.3)
    levels = [v["lead_in_lufs"] + v["match_gain_db"] for v in versions.values()]
    assert max(levels) - min(levels) < 0.01


def test_naive_gains_are_the_renderers_straight_line():
    plan = make_plan()
    naive = data.naive_as_plan(plan)
    for stem in ("drums", "bass", "other", "vocals"):
        assert gain_at(naive["gains"]["outgoing"][stem], 4) == pytest.approx(0.75)
        assert gain_at(naive["gains"]["incoming"][stem], 4) == pytest.approx(0.25)
    assert naive["outgoing"]["level_gain"] == 1.0
    assert plan["outgoing"]["level_gain"] == 0.9  # the baseline plan is not changed


def test_warnings_come_from_the_real_validator(project):
    detail = data.pair_detail(project, "a_to_b")
    analyses = {t: fake_analysis(t) for t in "ab"}
    baseline = detail["versions"]["baseline"]
    assert (baseline["errors"], baseline["warnings"]) == validate_dnb(make_plan(), analyses)
    naive = detail["versions"]["naive"]
    assert naive["checked_afterwards"] and naive["bass_switch"] is None
    assert any("bass" in e for e in naive["errors"])


def test_track_status_and_beats(project):
    tracks = data.pair_detail(project, "a_to_b")["tracks"]
    assert tracks["outgoing"]["beat_one"]["confirmed_by_expert"] is False
    assert tracks["incoming"]["beat_one"]["confirmed_by_expert"] is True
    beats = tracks["outgoing"]["beats"]
    assert np.allclose(beats[::4], fake_analysis("a")["downbeats"], atol=1e-3)
    assert np.allclose(np.diff(beats), BAR / 4, atol=1e-3)


def test_sections_use_measured_labels(project):
    found = data.sections(fake_analysis("a"), "One")
    assert [s["label"] for s in found] == ["Light", "Drop", "Drums + bass", "Drums + bass"]
    assert all(a["end_s"] == b["start_s"] for a, b in zip(found, found[1:]))


def test_analysis_is_cached_until_forced(project):
    data.pair_detail(project, "a_to_b")
    assert len(project.calls) == 2
    data.pair_detail(project, "a_to_b")
    assert len(project.calls) == 2
    data.pair_detail(project, "a_to_b", force=True)
    assert len(project.calls) == 4


def test_curves_are_the_plans_gains_times_the_level(project):
    v = data.pair_detail(project, "a_to_b")["versions"]["baseline"]
    plan, start = make_plan(), v["transition"]["start_s"]
    for role in ("outgoing", "incoming"):
        for stem, points in v["curves"][role].items():
            saved = plan["gains"][role][stem]
            assert [g for _, g in points] == pytest.approx([g * 0.9 for _, g in saved])
            assert [t for t, _ in points] == pytest.approx(
                [start + bar * BAR for bar, _ in saved], abs=1e-5)
    # The bass steps down and up at the same instant, on the bass switch marker.
    down, up = v["curves"]["outgoing"]["bass"], v["curves"]["incoming"]["bass"]
    assert down[1][0] == down[2][0] == up[1][0] == up[2][0]
    assert down[1][0] == pytest.approx(v["bass_switch"]["mix_s"], abs=1e-3)


def test_llm_reasons_are_shown_word_for_word(project):
    reasons = {f"{n}_reason": f"  Because {n}, \u2013 exactly.  " for n in
               ("outgoing_cue", "incoming_cue", "bass_switch", "length")}
    project.plan("a_to_b", "llm").write_text(json.dumps(
        {**make_plan(), "llm_decision": reasons}))
    versions = data.pair_detail(project, "a_to_b")["versions"]
    shown = {f"{d['id']}_reason": d["reason"] for d in versions["llm"]["decisions"]}
    assert shown == reasons
    assert versions["naive"]["decisions"] == []


def test_a_missing_llm_reason_is_not_replaced(project):
    chosen = data.pair_detail(project, "a_to_b")["versions"]["llm"]["decisions"]
    assert len(chosen) == 4 and all(d["reason"] is None for d in chosen)


def test_baseline_rules_match_what_the_planner_does(monkeypatch):
    """The rule texts are only true while make_rolling_plan() really works like this."""
    seen = {}
    monkeypatch.setattr(rolling, "build_plan", lambda *a: seen.update(args=a) or {})
    tracks = {t: fake_analysis(t) for t in "ab"}
    for t in tracks.values():
        t["downbeats"] = [START[t["track_id"]] + b * BAR for b in range(161)]
        t["bass_active"] = t["drums_active"] = [48 <= b < 136 for b in range(160)]
        t["drops_bar"] = [8, 48, 80]
    rolling.make_rolling_plan(tracks["a"], tracks["b"], {})
    out_bar, in_bar, length, swap = seen["args"][3:7]
    assert (length, swap) == (32, 16)
    assert in_bar == 48 - 16  # the drop at 8 has too little room before it
    assert out_bar == 112  # 32 before the end at 136 is 104, so the next 16-bar line


def test_stem_peaks_share_one_scale(project, tmp_path, monkeypatch):
    levels = {"drums": 0.8, "bass": 0.4, "other": 0.2, "vocals": 0.0}
    for name, level in levels.items():
        save_wav(tmp_path / f"{name}.wav", np.full((RATE * 2, 2), level, np.float32), RATE)
    monkeypatch.setattr(data, "get_stems", lambda *a, **k: {
        "stems": {name: tmp_path / f"{name}.wav" for name in levels}})
    found = data.stem_peaks(project, "a")
    assert {n: max(p) for n, p in found["stems"].items()} == {
        "drums": 255, "bass": 128, "other": 64, "vocals": 0}
    assert len(found["stems"]["drums"]) == 2 * found["per_second"]


def test_api(project, tmp_path):
    client = TestClient(create_app(project, dist=tmp_path / "none"),
                        base_url="http://127.0.0.1")
    assert client.get("/api/pairs").json()[0]["id"] == "a_to_b"
    assert client.get("/api/pairs/a_to_b").json()["phrase_bars"] == 16
    peaks = client.get("/api/tracks/a/peaks").json()
    assert len(peaks["full"]) == 90 * peaks["per_second"] and max(peaks["full"]) == 255
    mix = client.get("/api/mixes/a_to_b/llm")
    assert mix.content == project.mix("a_to_b", "llm").read_bytes()
    for missing in ("/api/pairs/nope", "/api/tracks/nope/peaks", "/api/mixes/a_to_b/x",
                    "/api/mixes/..%2F..%2F.env/llm"):
        assert client.get(missing).status_code == 404
    assert client.get("/").status_code == 503  # the page is not built
    assert client.get("/api/pairs", headers={"host": "evil.example"}).status_code == 400


def test_identical_mixes_are_reported(project):
    assert data.pair_detail(project, "a_to_b")["identical"] == []
    project.mix("a_to_b", "llm").write_bytes(project.mix("a_to_b", "baseline").read_bytes())
    assert data.pair_detail(project, "a_to_b")["identical"] == [["baseline", "llm"]]


def test_loudness_is_matched_when_the_lead_ins_do_not_overlap(project):
    """The LLM starts 26 bars later. Mixes at twice and half the track's level."""
    bars = 26
    plan = make_plan(out_bar=16 + bars)
    project.plan("a_to_b", "llm").write_text(json.dumps(plan))
    save_wav(project.mix("a_to_b", "baseline"), noise(32 * BAR, 0.2), RATE)
    save_wav(project.mix("a_to_b", "naive"), noise(32 * BAR, 0.2), RATE)
    save_wav(project.mix("a_to_b", "llm"), noise(32 * BAR, 0.05), RATE)
    versions = data.pair_detail(project, "a_to_b")["versions"]
    gains = {n: v["match_gain_db"] for n, v in versions.items()}
    assert gains["llm"] == 0.0
    assert gains["baseline"] == pytest.approx(-12.0, abs=0.3)


def test_a_song_that_is_only_partly_usable_says_so(project):
    analysis = {**fake_analysis("a", None, 0), "key_estimate": {}}
    assert data.track_info(project, "a", analysis)["grid"]["usable_s"] is None
    analysis["grid_report"] = {**analysis["grid_report"], "usable_fraction": 0.8,
                               "usable_s": [20.0, 90.0]}
    assert data.track_info(project, "a", analysis)["grid"]["usable_s"] == [20.0, 90.0]


def test_a_download_gets_the_song_names_and_the_same_audio(project):
    client = TestClient(create_app(project), base_url="http://127.0.0.1")
    for version, label in (("naive", "Naive"), ("baseline", "Baseline"), ("llm", "LLM")):
        answer = client.get(f"/api/mixes/a_to_b/{version}?download=true")
        assert answer.content == project.mix("a_to_b", version).read_bytes()
        header = answer.headers["content-disposition"]
        assert header.startswith("attachment") and f"({label}).wav" in unquote(header)
        assert "One into" in unquote(header)
    assert "content-disposition" not in client.get("/api/mixes/a_to_b/llm").headers
    project.mix("a_to_b", "llm").unlink()
    assert client.get("/api/mixes/a_to_b/llm?download=true").status_code == 404


def test_odd_song_names_still_give_a_valid_file_name(project):
    text = project.tracks_csv.read_text().replace("One", "A/B: C?").replace("Two", "Ночь")
    project.tracks_csv.write_text(text, encoding="utf-8")
    pair = data.list_pairs(project)[0]
    assert data.download_name(pair, "llm") == "X - AB C into X - Ночь (LLM).wav"
    client = TestClient(create_app(project), base_url="http://127.0.0.1")
    header = client.get("/api/mixes/a_to_b/llm?download=true").headers["content-disposition"]
    assert "Ночь" in unquote(header)


def test_a_long_song_gets_its_whole_waveform():
    signal = np.zeros(300 * 44100, np.float32)  # 5 minutes
    signal[-10] = 0.5
    peaks = data.loudest_per_step(signal, 44100, data.PEAKS_PER_SECOND)
    assert len(peaks) == 300 * data.PEAKS_PER_SECOND
    assert peaks[-1] == 0.5 and peaks[:-1].max() == 0


def test_an_analysis_made_by_other_code_is_not_reused(project, monkeypatch):
    data.track_analysis(project, "a", 0)
    data.track_analysis(project, "a", 0)
    assert len(project.calls) == 1
    monkeypatch.setattr(data, "ANALYZED_BY", ["another version"])
    data.track_analysis(project, "a", 0)
    assert len(project.calls) == 2

"""Tests for scripts/render_dnb_naive.py. The audio here is synthetic."""
import importlib.util
import json

import numpy as np
import pytest

from djmix import config
from djmix.audio_io import load_wav, save_wav

BAR = 240.0 / 174.0


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "render_dnb_naive", config.ROOT / "scripts" / "render_dnb_naive.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("PLANS_DIR", "MIXES_DIR", "QA_DIR"):
        folder = tmp_path / name
        folder.mkdir()
        monkeypatch.setattr(module, name, folder)

    # One track is a constant 0.5 and the other a constant 0.25, so the fade can be read off.
    for name, value in (("a", 0.5), ("b", 0.25)):
        save_wav(tmp_path / f"{name}.wav",
                 np.full((int(30 * config.SAMPLE_RATE), 2), value, np.float32),
                 config.SAMPLE_RATE)
    side = lambda name, cue: {"track_id": name, "wav": str(tmp_path / f"{name}.wav"),
                              "bpm": 174.0, "cue_s": cue, "level_gain": 0.5}
    plan = {"schema_version": "1", "pair": "a_to_b", "outgoing": side("a", 4 * BAR),
            "incoming": {**side("b", 0.0), "time_stretch_ratio": 1.0},
            "transition": {"length_bars": 8, "lead_in_bars": 4, "lead_out_bars": 4,
                           "bar_seconds": BAR}, "gains": {}}
    (module.PLANS_DIR / "a_to_b_dnb_rolling.json").write_text(json.dumps(plan))
    return module


def test_it_is_a_straight_crossfade_without_level_matching(script):
    script.main([])
    mix, rate = load_wav(script.MIXES_DIR / "a_to_b_dnb_rolling_naive.wav")
    at = lambda bar: float(mix[int(bar * BAR * rate), 0])
    scale = at(2) / 0.5
    assert at(6) / scale == pytest.approx(0.5 * 0.75 + 0.25 * 0.25, abs=1e-3)
    assert at(8) / scale == pytest.approx(0.5 * 0.5 + 0.25 * 0.5, abs=1e-3)
    assert at(14) / scale == pytest.approx(0.25, abs=1e-3)
    record = json.loads((script.QA_DIR / "a_to_b_dnb_rolling_naive.json").read_text())
    assert record["based_on_plan"] == "a_to_b_dnb_rolling.json"


def test_it_never_overwrites(script):
    script.main([])
    path = script.MIXES_DIR / "a_to_b_dnb_rolling_naive.wav"
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="Not overwriting"):
        script.main([])
    assert path.read_bytes() == before


def test_one_pair_is_never_overwritten_when_called_directly(script):
    script.main([])
    path = script.MIXES_DIR / "a_to_b_dnb_rolling_naive.wav"
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="Not overwriting"):
        script.render_pair(script.PLANS_DIR / "a_to_b_dnb_rolling.json")
    assert path.read_bytes() == before


def test_an_unknown_pair_is_refused(script):
    with pytest.raises(SystemExit, match="No baseline plan"):
        script.main(["--pair", "x", "y"])

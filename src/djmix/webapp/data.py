"""Everything the mix player shows, as JSON, built from the saved D&B plans and mixes.

Nothing musical is decided here. Plans, mixes and results are read from disk. The grid,
drops, key, loudness and warnings come from the existing pipeline functions. The slow ones
are cached in data/cache/webapp/ and are recomputed when a track or a rule changes.

TIME. Three clocks are used, always in seconds:
  - track time: position in one original track.
  - mix time:   position in one mix WAV.
  - the shared timeline: outgoing track time, counted from the earliest mix start. The
    versions are lined up on it, so one position is the same outgoing moment in all of them.
"""
import copy
import csv
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from djmix import config
from djmix.analyze.beats import file_sha1
from djmix.analyze.key import estimate_key
from djmix.audio_io import load_wav, wav_info
from djmix.dnb.analyze import analyze_track
from djmix.dnb.llm_planner import summarise
from djmix.dnb.profile import PROFILE, PROFILE_FILE, RULES, read_tracks
from djmix.dnb.validate_dnb import validate_dnb
from djmix.plan import STEM_NAMES, load_plan, required_span
from djmix.planners.baseline import integrated_lufs
from djmix.separate import get_stems

VERSIONS = ("naive", "baseline", "llm")
PEAKS_PER_SECOND = 200
STEM_PEAKS_PER_SECOND = 100
# The rules and the code that analyze a song. A saved analysis is only reused while these are
# the same. Read once at the start: a program that was started before a change still runs the
# old code, and must not save its answers as if the new code had made them.
ANALYZED_BY = [file_sha1(path) for path in (
    PROFILE_FILE, *(config.ROOT / "src" / "djmix" / name for name in (
        "dnb/analyze.py", "dnb/beat_one.py", "dnb/drum_grid.py", "dnb/grid_repair.py",
        "analyze/energy.py", "analyze/key.py")))]
# The name each version has in the file names. The naive mix copies the baseline's cues.
FILE_NAMES = {"naive": "rolling_naive", "baseline": "rolling", "llm": "llm"}
CACHE_VERSION = 1  # raise this when the cached content changes shape


class NotFound(LookupError):
    """The pair, track or mix is not in the project."""


@dataclass(frozen=True)
class Paths:
    """Where the project keeps its D&B files. Tests use a temporary folder instead."""
    tracks_csv: Path = config.ROOT / "data" / "dnb_tracks.csv"
    baseline_plans: Path = config.ROOT / "plans" / "dnb_rolling"
    llm_plans: Path = config.ROOT / "plans" / "dnb_llm"
    mixes: Path = config.MIXES_DIR / "dnb"
    qa: Path = config.QA_DIR / "dnb"
    cache: Path = config.ROOT / "data" / "cache" / "webapp"
    uploads: Path = config.ROOT / "data" / "uploads"  # songs dropped on the page

    def plan(self, pair, version):
        # The naive mix has no plan of its own: it reuses the baseline's cues and length.
        version = "llm" if version == "llm" else "baseline"
        folder = self.llm_plans if version == "llm" else self.baseline_plans
        return folder / f"{pair}_dnb_{FILE_NAMES[version]}.json"

    def mix(self, pair, version):
        return self.mixes / f"{pair}_dnb_{FILE_NAMES[version]}.wav"

    def report(self, pair, version):
        return self.qa / f"{pair}_dnb_{FILE_NAMES[version]}.json"


# ---------------------------------------------------------------- cache

_locks, _locks_guard = {}, threading.Lock()


def cached(paths, name, key_parts, compute, force=False):
    """Return compute()'s JSON result, reusing the saved file when nothing has changed."""
    key = hashlib.sha1(json.dumps([CACHE_VERSION, *key_parts]).encode()).hexdigest()[:12]
    path = paths.cache / f"{name}_{key}.json"
    with _locks_guard:
        lock = _locks.setdefault(str(path), threading.Lock())
    with lock:  # two requests for the same thing must not both compute it
        if path.exists() and not force:
            return json.loads(path.read_text(encoding="utf-8"))
        result = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result), encoding="utf-8")
        temporary.replace(path)  # a stopped run never leaves half a file behind
        return result


# ---------------------------------------------------------------- finding things

def list_pairs(paths):
    """Every pair that has a D&B plan, with the versions that have a mix on disk."""
    names = {p.name.removesuffix(f"_dnb_{kind}.json")
             for folder, kind in ((paths.baseline_plans, FILE_NAMES["baseline"]),
                                  (paths.llm_plans, FILE_NAMES["llm"]))
             for p in folder.glob(f"*_dnb_{kind}.json")}
    tracks, pairs = read_tracks(paths.tracks_csv), []
    for name in sorted(names):
        plan_path = next(p for p in (paths.plan(name, "baseline"), paths.plan(name, "llm"))
                         if p.exists())
        plan = load_plan(plan_path)
        ids = {role: plan[role]["track_id"] for role in ("outgoing", "incoming")}
        mixes = {v: paths.mix(name, v) for v in VERSIONS
                 if paths.mix(name, v).exists() and paths.plan(name, v).exists()}
        pairs.append({
            "id": name,
            **{role: {"id": t, "title": tracks[t]["title"] if t in tracks else t}
               for role, t in ids.items()},
            "versions": list(mixes),
            "lengths_s": {v: round(wav_info(mix)[0], 1) for v, mix in mixes.items()},
            "made": max((mix.stat().st_mtime for mix in mixes.values()), default=0),
        })
    return pairs


def download_name(pair, version):
    """'Song A into Song B (LLM).wav', without characters that Windows refuses."""
    label = {"naive": "Naive", "baseline": "Baseline", "llm": "LLM"}[version]
    titles = [re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", pair[role]["title"])[:80].strip()
              for role in ("outgoing", "incoming")]
    return f"{titles[0]} into {titles[1]} ({label}).wav"


def beat_one_confirmed(paths, track_id):
    """True only when someone wrote "yes" in the beat1_confirmed column for this track."""
    with paths.tracks_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["track_id"] == track_id:
                return (row.get("beat1_confirmed") or "").strip().lower() == "yes"
    return False


# ---------------------------------------------------------------- tracks

def track_wav(paths, track_id):
    """The converted WAV of one track in the list."""
    tracks = read_tracks(paths.tracks_csv)
    if track_id not in tracks:
        raise NotFound(f"{track_id} is not in {paths.tracks_csv.name}.")
    wav = tracks[track_id]["wav"]
    if not wav.exists():
        raise NotFound(f"The audio of {track_id} is missing: {wav.name}")
    return wav


def track_analysis(paths, track_id, shift, phrase_start_s=None, force=False):
    """analyze_track() plus the key estimate, cached."""
    wav = track_wav(paths, track_id)

    def compute():
        analysis = analyze_track(track_id, wav, shift, phrase_start_s)
        key = estimate_key(wav)
        analysis["key_estimate"] = {k: key[k] for k in ("name", "camelot", "runner_up",
                                                        "confidence")}
        return analysis

    return cached(paths, f"analysis_{track_id}",
                  [file_sha1(wav), ANALYZED_BY, shift, phrase_start_s], compute, force)


def sections(analysis, title):
    """The pipeline's 16-bar sections, labelled only with what was measured in them."""
    summary = summarise(analysis, title)
    downbeats = analysis["downbeats"]
    outro = summary["outro_after_last_full_section"]
    outro_bar = outro[0] if outro else len(downbeats)

    def label(first, last):
        if first >= outro_bar:
            return "Outro"
        if first in analysis["drops_bar"]:
            return "Drop"
        half = (last - first) / 2
        bass = sum(analysis["bass_active"][first:last]) >= half
        drums = sum(analysis["drums_active"][first:last]) >= half
        return {(True, True): "Drums + bass", (True, False): "Bass",
                (False, True): "Drums"}.get((bass, drums), "Light")

    found = []
    for section in summary["sections"]:
        first, last = section["bars"][0], section["bars"][1] + 1
        # The outro can start inside a section, so that section is split there.
        cuts = [first, outro_bar, last] if first < outro_bar < last else [first, last]
        for a, b in zip(cuts, cuts[1:]):
            if found and found[-1]["label"] == label(a, b) == "Outro":
                found[-1].update(last_bar=b - 1, end_s=downbeats[b])
                continue
            found.append({"label": label(a, b), "first_bar": a, "last_bar": b - 1,
                          "start_s": downbeats[a], "end_s": downbeats[b]})
    return found


def track_info(paths, track_id, analysis):
    """What the player shows about one track. All times are track time."""
    title = read_tracks(paths.tracks_csv)[track_id]["title"]
    report, one = analysis["grid_report"], analysis["beat_one"]
    downbeats = np.asarray(analysis["downbeats"])
    # The repaired grid is steady, so beats 2 to 4 sit evenly between two downbeats.
    beats = (downbeats[:-1, None] + np.diff(downbeats)[:, None] * np.arange(4) / 4).ravel()
    return {
        "id": track_id, "title": title, "duration_s": analysis["duration_s"],
        "bpm": round(analysis["bpm"], 2),
        "key": analysis["key_estimate"],
        "grid": {"repaired": True, "from_drums": report.get("method") == "drum_hits",
                 "fit_fraction": report["fit_fraction"],
                 "bars_filled_in": report["bars_filled_in"],
                 "strays_removed": report["duplicates_or_strays_removed"],
                 # Only part of the song was steady enough to use, or None for all of it.
                 "usable_s": report["usable_s"] if report["usable_fraction"] < 1 else None,
                 "phrase_marked_s": analysis.get("phrase_start_s"),
                 "phrase_from_drop": analysis.get("phrases_from") == "first_drop"},
        "beat_one": {"confirmed_by_expert": beat_one_confirmed(paths, track_id),
                     "automatic_confidence": one["confidence"],
                     "manual_shift": analysis["manual_shift"]},
        "beats": [round(float(t), 4) for t in [*beats, downbeats[-1]]],  # every 4th is beat 1
        "sections": sections(analysis, title),
        "drops_s": [downbeats[b] for b in analysis["drops_bar"]],
    }


def loudest_per_step(signal, rate, per_second):
    """The loudest sample in each short step of a signal."""
    count = int(np.ceil(len(signal) / rate * per_second))
    # float64: whole numbers overflow on Windows in songs longer than about 4 minutes.
    edges = np.round(np.arange(count, dtype=np.float64) * rate / per_second).astype(int)
    return np.maximum.reduceat(np.abs(signal), edges)


def as_bytes(peaks, top):
    """Scale so that `top` becomes 255, as whole numbers for the browser."""
    return np.round(255 * np.minimum(peaks / max(top, 1e-9), 1)).astype(int).tolist()


def track_peaks(paths, track_id, force=False):
    """Loudest sample in every 5 ms, for the whole signal and for its low end (0 to 255)."""
    from scipy.signal import butter, sosfiltfilt

    wav = track_wav(paths, track_id)

    def compute():
        audio, rate = load_wav(wav)
        mono = audio.mean(axis=1)
        low = sosfiltfilt(butter(4, 150, "low", fs=rate, output="sos"), mono)
        full, low = (loudest_per_step(s, rate, PEAKS_PER_SECOND) for s in (mono, low))
        return {"per_second": PEAKS_PER_SECOND, "full": as_bytes(full, full.max()),
                "low": as_bytes(low, full.max())}

    return cached(paths, f"peaks_{track_id}", [file_sha1(wav), PEAKS_PER_SECOND], compute,
                  force)


def stem_peaks(paths, track_id, force=False):
    """The same for the four separated stems. One scale, so quiet stems look quiet."""
    wav = track_wav(paths, track_id)

    def compute():
        files = get_stems(wav, track_id=track_id, region_name="full")["stems"]

        def read(name):
            audio, rate = load_wav(files[name])
            return loudest_per_step(audio.mean(axis=1), rate, STEM_PEAKS_PER_SECOND)

        with ThreadPoolExecutor(2) as pool:
            peaks = dict(zip(STEM_NAMES, pool.map(read, STEM_NAMES)))
        top = max(float(p.max()) for p in peaks.values())
        return {"per_second": STEM_PEAKS_PER_SECOND,
                "stems": {name: as_bytes(p, top) for name, p in peaks.items()}}

    return cached(paths, f"stems_{track_id}", [file_sha1(wav), STEM_PEAKS_PER_SECOND],
                  compute, force)


# ---------------------------------------------------------------- versions

def naive_as_plan(baseline):
    """The baseline plan with the naive mix's real gains, so the same checks can read it.

    render_naive() fades the full mixes in a straight line over the whole transition and
    does not match levels, which is the same as giving every stem that one line.
    """
    plan = copy.deepcopy(baseline)
    length = plan["transition"]["length_bars"]
    plan["planner"] = "naive"
    for role, (start, end) in (("outgoing", (1.0, 0.0)), ("incoming", (0.0, 1.0))):
        plan["gains"][role] = {s: [[0, start], [length, end]] for s in STEM_NAMES}
        plan[role]["level_gain"] = 1.0
    return plan


def volume_curves(plan, start, bar_seconds):
    """Each stem's volume as [mix time, gain] points, joined by straight lines.

    These are the plan's own points, times the level gain, exactly as the renderer uses
    them. Two points at one time are an instant step.
    """
    return {role: {stem: [[round(start + bar * bar_seconds, 6),
                           round(gain * plan[role]["level_gain"], 6)]
                          for bar, gain in plan["gains"][role][stem]]
                   for stem in STEM_NAMES}
            for role in ("outgoing", "incoming")}


def decisions(plan, version, start, bar_seconds):
    """The four choices behind a plan, when each one happens, and why it was made.

    LLM: the model's saved words, unchanged. Baseline: the fixed rule in rolling.py, with
    its numbers read from rules_dnb.yaml. Naive: nothing, because it chose nothing.
    """
    if version == "naive":
        return []
    move = plan["transition"]
    length, swap = move["length_bars"], move["bass_swap_bar"]
    out, inc = plan["outgoing"], plan["incoming"]
    end = start + length * bar_seconds
    choices = [
        ("outgoing_cue", "Outgoing cue", f"{out['track_id']} bar {out['cue_downbeat_index']}",
         start),
        ("incoming_cue", "Incoming cue", f"{inc['track_id']} bar {inc['cue_downbeat_index']}",
         start),
        ("bass_switch", "Bass switch", f"Transition bar {swap}", start + swap * bar_seconds),
        ("length", "Length", f"{length} bars", end),
    ]
    if version == "llm":
        saved = plan.get("llm_decision") or {}
        reasons = {name: saved.get(f"{name}_reason") for name, *_ in choices}
    else:
        fade_in, fade_out = (PROFILE["rolling"][k] for k in ("fade_in_bars", "fade_out_bars"))
        reasons = {
            "outgoing_cue": f"Start {length} bars before a high section ends, or on the next "
                            f"{PROFILE['style']['phrase_bars']}-bar line. Use the latest one "
                            f"that fits.",
            "incoming_cue": f"Start {fade_in} bars before a drop. Use the first drop with "
                            f"enough room.",
            "bass_switch": "Always switch on the new track's drop, where its fade-in ends.",
            "length": f"Always {fade_in} bars to fade in, then {fade_out} bars to fade out.",
        }
    return [{"id": name, "title": title, "value": value, "mix_s": round(at, 4),
             "reason": reasons[name]} for name, title, value, at in choices]


def version_info(paths, pair, version, analyses):
    """One version of a mix: how it sits on the clocks, its key moments and its checks."""
    plan = load_plan(paths.plan(pair, version))
    if version == "naive":
        plan = naive_as_plan(plan)
    move, incoming = plan["transition"], plan["incoming"]
    duration, rate, _ = wav_info(paths.mix(pair, version))

    # The renderer places the transition on a whole sample, so the same rounding is used.
    start = round(move["lead_in_bars"] * move["bar_seconds"] * rate) / rate
    end = start + move["length_bars"] * move["bar_seconds"]
    out_start, _ = required_span(plan, "outgoing")
    ratio = incoming["time_stretch_ratio"]

    beat = move["bar_seconds"] / 4
    cue, downbeats = incoming["cue_downbeat_index"], analyses["incoming"]["downbeats"]
    drops = []
    for bar in analyses["incoming"]["drops_bar"]:
        at = start + (downbeats[bar] - incoming["cue_s"]) / ratio
        # A drop on the very last beat is cut off by the end of the file, so not heard.
        if bar >= cue and at < duration - beat:
            drops.append({"mix_s": round(at, 4), "transition_bar": bar - cue,
                          "track_bar": bar})

    errors, warnings = validate_dnb(
        plan, {plan[role]["track_id"]: analyses[role] for role in ("outgoing", "incoming")})
    qa_path = paths.report(pair, version)
    qa = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.exists() else {}
    alignment = qa.get("alignment")
    return {
        "duration_s": duration,
        "outgoing_start_s": round(out_start, 6),  # track time at mix time 0
        "incoming_cue_s": incoming["cue_s"],       # track time at the transition start
        "time_stretch_ratio": ratio,
        "transition": {"start_s": start, "end_s": end, "length_bars": move["length_bars"],
                       "bar_seconds": move["bar_seconds"]},
        "bass_switch": None if version == "naive" else {
            "mix_s": round(start + move["bass_swap_bar"] * move["bar_seconds"], 4),
            "transition_bar": move["bass_swap_bar"]},
        "drops": drops,
        "curves": volume_curves(plan, start, move["bar_seconds"]),
        "decisions": decisions(plan, version, start, move["bar_seconds"]),
        # The naive version never went through the validator, so its result is a comparison.
        "checked_afterwards": version == "naive",
        "errors": errors, "warnings": warnings,
        "alignment": alignment and {"verdict": alignment["verdict"],
                                    "kick_difference_ms": alignment["kick_difference_ms"]},
    }


def add_shared_timeline(versions):
    """Give each version its start on the shared timeline (see TIME at the top)."""
    first = min(v["outgoing_start_s"] for v in versions.values())
    for version in versions.values():
        version["timeline_start_s"] = round(version["outgoing_start_s"] - first, 6)


def add_loudness(paths, pair, versions, outgoing_id, force=False):
    """Playback gains that make the versions equally loud where they play the same audio.

    That is the outgoing track alone, before any transition starts. Matching there keeps
    the real loudness differences of the transitions audible. Louder versions are turned
    down and nothing is turned up, so matching can never cause clipping.

    If the versions share no such stretch, each one is compared with the original track
    over its own lead-in instead. That gives how much each mix changed the track's level.
    """
    begin = max(v["timeline_start_s"] for v in versions.values())
    stop = min(v["timeline_start_s"] + v["transition"]["start_s"] for v in versions.values())
    shared = stop - begin >= 5.0  # too short a stretch gives no reliable reading

    def lufs(name, wav, span):
        return cached(paths, f"loudness_{pair}_{name}", [file_sha1(wav), span],
                      lambda: float(integrated_lufs(wav, *span)), force)

    levels = []
    for name, version in versions.items():
        at, lead_in = version["timeline_start_s"], version["transition"]["start_s"]
        span = [begin - at, stop - at] if shared else [0.0, lead_in]
        level = version["lead_in_lufs"] = (
            lufs(name, paths.mix(pair, name), span) if shared or lead_in >= 5.0 else None)
        if level is not None and not shared:
            first = version["outgoing_start_s"]
            level -= lufs(f"{name}_track", track_wav(paths, outgoing_id),
                          [first, first + lead_in])
        levels.append(level)
    for version in versions.values():
        version["match_gain_db"] = 0.0
    if None not in levels and all(np.isfinite(levels)):
        for version, level in zip(versions.values(), levels):
            version["match_gain_db"] = round(min(levels) - level, 3)


def identical_versions(paths, pair, names):
    """Pairs of versions whose mix files are the same, byte for byte."""
    sums = {name: file_sha1(paths.mix(pair, name)) for name in names}
    return [[a, b] for i, a in enumerate(names) for b in names[i + 1:] if sums[a] == sums[b]]


def pair_detail(paths, pair, force=False):
    """Everything the player needs for one direction."""
    found = next((p for p in list_pairs(paths) if p["id"] == pair), None)
    if found is None:
        raise NotFound(f"There is no saved mix called {pair}.")
    detail = {**found, "tracks": {}, "versions": {}, "missing": {}}
    for version in VERSIONS:
        if version not in found["versions"]:
            what = "plan" if not paths.plan(pair, version).exists() else "mix file"
            detail["missing"][version] = f"No saved {what}."
    if not found["versions"]:
        return detail

    # The plan stores the hand corrections it was made with, so the grid always fits the mix.
    any_plan = load_plan(paths.plan(pair, found["versions"][-1]))
    roles = ("outgoing", "incoming")
    with ThreadPoolExecutor(2) as pool:  # both tracks at once, as in make_dnb_mix.py
        analyses = dict(zip(roles, pool.map(
            lambda role: track_analysis(paths, any_plan[role]["track_id"],
                                        any_plan[role].get("beat_one_manual_shift", 0),
                                        any_plan[role].get("phrase_start_s"), force),
            roles)))
    for role in roles:
        detail["tracks"][role] = track_info(paths, any_plan[role]["track_id"],
                                            analyses[role])
    for version in found["versions"]:
        detail["versions"][version] = version_info(paths, pair, version, analyses)
    add_shared_timeline(detail["versions"])
    add_loudness(paths, pair, detail["versions"], any_plan["outgoing"]["track_id"], force)
    detail["phrase_bars"] = PROFILE["style"]["phrase_bars"]
    detail["identical"] = identical_versions(paths, pair, found["versions"])
    return detail

"""Analyze one D&B track: repaired grid, beat 1, phrases, per-bar activity and drops."""
import librosa
import numpy as np

from djmix.analyze.beats import get_beats
from djmix.analyze.energy import levels_per_bar
from djmix.audio_io import wav_info
from djmix.dnb.beat_one import kick_offset_s, phrase_origin, score_positions
from djmix.dnb.grid_repair import downbeats_from_beats, repair_grid
from djmix.dnb.profile import PROFILE
from djmix.separate import get_stems

ANALYSIS_RATE = 22050


def active(levels, below_loud_db, floor_dbfs):
    """Bars within below_loud_db of the stem's own loud bars, and above the floor."""
    loud = np.percentile(levels, 95)
    return [bool(v > max(loud - below_loud_db, floor_dbfs)) for v in levels]


def find_drops(bass, drums, origin, phrase_bars=16, profile=None):
    """Phrase lines where the main bassline and the full drums arrive together."""
    limits = (PROFILE if profile is None else profile)["drop"]
    both = [b and d for b, d in zip(bass, drums)]
    drops = []
    for bar in range(origin, len(both), phrase_bars):
        after, before = both[bar:bar + phrase_bars], both[max(0, bar - 4):bar]
        if (sum(after) >= limits["min_active_bars_of_16"]
                and sum(before) <= limits["max_active_bars_before"]):
            drops.append(bar)
    return drops


def analyze_track(track_id, wav, manual_shift=0):
    """Return everything the planner needs, as one JSON-friendly dict."""
    duration, _, _ = wav_info(wav)
    _, detected = get_beats(wav, track_id=track_id)
    mix, rate = librosa.load(wav, sr=ANALYSIS_RATE, mono=True)
    onsets = librosa.onset.onset_strength(y=mix, sr=rate, hop_length=64)
    grid = repair_grid(detected, duration, np.arange(len(onsets)) * 64 / rate, onsets)

    record = get_stems(wav, track_id=track_id, region_name="full")  # cached after first run
    stems = {name: librosa.load(path, sr=ANALYSIS_RATE, mono=True)[0]
             for name, path in record["stems"].items()}

    # Beat 1: position 0-3 in the beat list, then the manual shift on top.
    beats = grid["beats"]
    evidence = score_positions(stems["drums"], stems["bass"], rate, beats)
    position = (evidence["best"] + manual_shift) % 4
    offset, spread, kicks = kick_offset_s(stems["drums"], rate, beats[evidence["best"]::4])
    beats = beats + offset
    downbeats = downbeats_from_beats(beats, 0, position)

    phrase_bars = PROFILE["style"]["phrase_bars"]
    origin, support = phrase_origin(evidence["section_changes"], evidence["best"],
                                    phrase_bars)
    if evidence["best"] + manual_shift >= 4:
        origin = (origin + 1) % phrase_bars  # the shift wrapped: bar 0 is one bar earlier
    spans = [(i, a, b) for i, (a, b) in enumerate(zip(downbeats[:-1], downbeats[1:]))]
    levels = {name: levels_per_bar(stems[name], rate, spans) for name in stems}
    limits = PROFILE["activity"]
    bass = active(levels["bass"], limits["bass_below_loud_db"], limits["floor_dbfs"])
    drums = active(levels["drums"], limits["bass_below_loud_db"], limits["floor_dbfs"])
    vocals = active(levels["vocals"], limits["vocal_below_loud_db"], limits["floor_dbfs"])

    return {
        "track_id": track_id,
        "duration_s": round(duration, 3),
        "bpm": grid["bpm"],
        "grid_report": grid["report"],
        "beat_one": evidence,
        "manual_shift": manual_shift,
        "beat_one_position_used": position,
        "kick_offset_ms": round(offset * 1000, 1),
        "kick_offset_spread_ms": None if spread is None else round(spread * 1000, 1),
        "kicks_measured": kicks,
        "phrase_origin_bar": origin,
        "phrase_support": support,
        "downbeats": [round(float(t), 6) for t in downbeats],
        "bass_active": bass,
        "drums_active": drums,
        "vocal_active": vocals,
        "levels_dbfs": {n: [round(v, 1) for v in levels[n]] for n in levels},
        "drops_bar": find_drops(bass, drums, origin, phrase_bars),
    }

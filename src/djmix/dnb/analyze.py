"""Analyze one D&B track: repaired grid, beat 1, phrases, per-bar activity and drops."""
import librosa
import numpy as np

from djmix.analyze.beats import get_beats
from djmix.analyze.energy import levels_per_bar
from djmix.audio_io import wav_info
from djmix.dnb.beat_one import kick_offset_s, phrase_origin, score_positions
from djmix.dnb.drum_grid import drum_grid
from djmix.dnb.grid_repair import GridRejected, downbeats_from_beats, repair_grid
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


def drops_on_any_bar(bass, drums, phrase_bars=16):
    """Bars where full drums and bass arrive together, also when that is no phrase line."""
    found = []
    for bar in range(4, len(bass) - phrase_bars + 1):
        if (bass[bar] and drums[bar] and bar in find_drops(bass, drums, bar, phrase_bars)
                and (not found or bar - found[-1] >= phrase_bars)):
            found.append(bar)
    return found


def bar_at(downbeats, time_s, track_id):
    """The bar that starts at a time marked by hand. It must be within half a beat."""
    bar = int(np.argmin(np.abs(np.asarray(downbeats) - time_s)))
    if abs(downbeats[bar] - time_s) > (downbeats[1] - downbeats[0]) / 8:
        raise ValueError(f"{track_id}: phrase_start_s {time_s} is not on beat 1 of a bar. The "
                         f"nearest bar starts at {downbeats[bar]:.2f} s.")
    return bar


def steady_grid(track_id, wav, keep_whole=False):
    """(duration, repaired grid). Raises GridRejected. Quick: it needs no stems.

    The detected downbeats are tried first. Only when they fail, the drum hits are asked, so
    songs that already worked keep exactly the same grid.
    """
    duration, _, _ = wav_info(wav)
    tracker_beats, detected = get_beats(wav, track_id=track_id)
    mix, rate = librosa.load(wav, sr=ANALYSIS_RATE, mono=True)
    onsets = librosa.onset.onset_strength(y=mix, sr=rate, hop_length=64)
    times = np.arange(len(onsets)) * 64 / rate
    try:
        return duration, repair_grid(detected, duration, times, onsets, keep_whole=keep_whole)
    except GridRejected as by_downbeats:
        try:
            return duration, drum_grid(tracker_beats, detected, duration, times, onsets)
        except GridRejected as by_drums:
            raise GridRejected(f"{by_downbeats} Second check, by the drums: "
                               f"{by_drums}") from None


def analyze_track(track_id, wav, manual_shift=0, phrase_start_s=None):
    """Return everything the planner needs, as one JSON-friendly dict.

    phrase_start_s: a time where a person marked the start of a 16-bar phrase, or None to
    find the phrases automatically.
    """
    duration, grid = steady_grid(track_id, wav, keep_whole=phrase_start_s is not None)
    rate = ANALYSIS_RATE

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
    if phrase_start_s is not None:
        origin = bar_at(downbeats, phrase_start_s, track_id) % phrase_bars
    spans = [(i, a, b) for i, (a, b) in enumerate(zip(downbeats[:-1], downbeats[1:]))]
    levels = {name: levels_per_bar(stems[name], rate, spans) for name in stems}
    limits = PROFILE["activity"]
    bass = active(levels["bass"], limits["bass_below_loud_db"], limits["floor_dbfs"])
    drums = active(levels["drums"], limits["bass_below_loud_db"], limits["floor_dbfs"])
    vocals = active(levels["vocals"], limits["vocal_below_loud_db"], limits["floor_dbfs"])

    drops = find_drops(bass, drums, origin, phrase_bars)
    phrases_from = "section_changes" if phrase_start_s is None else "hand"
    if phrase_start_s is None and not drops and PROFILE["drop"]["align_phrases_to_first_drop"]:
        anywhere = drops_on_any_bar(bass, drums, phrase_bars)
        if anywhere:
            origin, phrases_from = anywhere[0] % phrase_bars, "first_drop"
            drops = find_drops(bass, drums, origin, phrase_bars)

    return {
        "track_id": track_id,
        "duration_s": round(duration, 3),
        "bpm": grid["bpm"],
        "grid_report": grid["report"],
        "beat_one": evidence,
        "manual_shift": manual_shift,
        "phrase_start_s": phrase_start_s,
        "beat_one_position_used": position,
        "kick_offset_ms": round(offset * 1000, 1),
        "kick_offset_spread_ms": None if spread is None else round(spread * 1000, 1),
        "kicks_measured": kicks,
        "phrase_origin_bar": origin,
        "phrase_support": support,
        "phrases_from": phrases_from,
        "downbeats": [round(float(t), 6) for t in downbeats],
        "bass_active": bass,
        "drums_active": drums,
        "vocal_active": vocals,
        "levels_dbfs": {n: [round(v, 1) for v in levels[n]] for n in levels},
        "drops_bar": drops,
    }

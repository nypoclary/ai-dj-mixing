"""Write one bar-indexed JSON feature summary per track to outputs/features/.

    python scripts/make_features.py --all
    python scripts/make_features.py --tracks t04

Covers only the regions that were separated (the v0 limitation), because vocal and bass
activity come from the stems and the stems only exist there.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config
from djmix.analyze.beats import get_beats, tempo_bpm
from djmix.analyze.energy import (active_spans, bar_spans, bass_activity, levels_per_bar,
                                  vocal_activity)
from djmix.analyze.key import estimate_key
from djmix.analyze.structure import detect_boundaries, fixed_16bar_blocks
from djmix.audio_io import load_wav
from djmix.plan import stem_region_spans
from djmix.render import find_stem_region

FEATURES_DIR = config.ROOT / "outputs" / "features"


def read_tracks():
    with config.TRACKS_CSV.open(encoding="utf-8", newline="") as f:
        return {row["track_id"]: row for row in csv.DictReader(f)}


def features_for_region(track_id, wav, downbeats, start_s, end_s):
    """Build the bar-indexed features for one separated region of one track."""
    spans = bar_spans(downbeats, start_s, end_s)
    if not spans:
        return None

    # Full mix: energy per bar.
    mix, sample_rate = load_wav(wav, start_s, end_s)
    energy = levels_per_bar(mix, sample_rate, spans, audio_start_s=start_s)

    # Stems: vocal and bass level per bar.
    folder, region_start = find_stem_region(track_id, start_s, end_s)
    vocals, _ = load_wav(folder / "vocals.wav", start_s - region_start, end_s - region_start)
    bass, _ = load_wav(folder / "bass.wav", start_s - region_start, end_s - region_start)
    vocal_levels = levels_per_bar(vocals, sample_rate, spans, audio_start_s=start_s)
    bass_levels = levels_per_bar(bass, sample_rate, spans, audio_start_s=start_s)

    vocal_flags = vocal_activity(vocal_levels)
    bass_flags = bass_activity(bass_levels)

    return {
        "start_s": round(start_s, 3),
        "end_s": round(end_s, 3),
        "n_bars": len(spans),
        "first_bar_index": spans[0][0],
        "bars": [
            {
                "bar": index,
                "start_s": round(bar_start, 3),
                "energy_dbfs": round(energy[i], 1),
                "vocal_dbfs": round(vocal_levels[i], 1),
                "vocal_active": vocal_flags[i],
                "bass_dbfs": round(bass_levels[i], 1),
                "bass_active": bass_flags[i],
            }
            for i, (index, bar_start, _) in enumerate(spans)
        ],
        "vocal_spans_s": active_spans(spans, vocal_flags),
        "bass_spans_s": active_spans(spans, bass_flags),
        # Both are reported. The fixed grid is the fallback and is always right about
        # phrase LENGTH; the detected boundaries try to say where sections actually start.
        "sections_16bar": fixed_16bar_blocks(downbeats, start_s=start_s, end_s=end_s),
        "detected_boundaries": detect_boundaries(spans, energy, bass_flags),
    }


def features_for_track(track_id, row):
    """Build the whole feature summary for one track."""
    wav = config.TRACKS_WAV_DIR / (Path(row["filename"]).stem + ".wav")
    beats, downbeats = get_beats(wav, track_id=track_id)

    regions = stem_region_spans(track_id)
    if not regions:
        raise SystemExit(f"No stems for {track_id}. Run scripts/separate_all.py first.")

    # Key over the widest separated span: more audio gives a steadier chroma.
    key = estimate_key(wav, regions[0][0], regions[-1][1])

    summary = {
        "track_id": track_id,
        "artist": row["artist"],
        "title": row["title"],
        "wav": wav.resolve().relative_to(config.ROOT).as_posix(),
        "bpm_coarse": round(float(tempo_bpm(beats, 1, 8)), 3),
        "bpm_guess_csv": row["bpm_guess"],
        "key": {
            "name": key["name"],
            "camelot": key["camelot"],
            "confidence": key["confidence"],
            "correlation": key["correlation"],
            "runner_up": key["runner_up"],
            "runner_up_camelot": key["runner_up_camelot"],
            "note": "Chroma + Krumhansl only. Checked against published keys by "
                    "scripts/check_keys.py (reference: data/key_reference.csv).",
        },
        "thresholds": {
            "vocal_active_dbfs": config.VOCAL_ACTIVE_DBFS,
            "bass_active_dbfs": config.BASS_ACTIVE_DBFS,
        },
        "section_detection": {
            "energy_jump_db": config.SECTION_ENERGY_JUMP_DB,
            "snap_bars": config.SECTION_SNAP_BARS,
            "note": "crude: energy jumps and bass start/stop, snapped to the 8-bar grid. "
                    "NOT checked against human annotations. The fixed 16-bar blocks "
                    "remain the fallback.",
        },
        "limitation": (
            "Only the separated transition regions are described. Sections are reported "
            "two ways: fixed 16-bar blocks, which are the FALLBACK and are only an "
            "assumption about phrase length, and boundaries detected from per-bar energy "
            "and bass changes. The detected boundaries are crude and are NOT checked "
            "against human annotations. (msaf was dropped: no better than chance.)"
        ),
        "regions": [],
    }
    for start_s, end_s in regions:
        region = features_for_region(track_id, wav, downbeats, start_s, end_s)
        if region is not None:
            summary["regions"].append(region)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--tracks", nargs="+", metavar="ID")
    args = parser.parse_args()

    tracks = read_tracks()
    wanted = sorted({t for pair in config.V0_PAIRS for t in pair}) if args.all else args.tracks
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    for track_id in wanted:
        if track_id not in tracks:
            raise SystemExit(f"{track_id} is not in {config.TRACKS_CSV}.")
        summary = features_for_track(track_id, tracks[track_id])
        path = FEATURES_DIR / f"{track_id}.json"
        path.write_text(json.dumps(summary, indent=2))

        key = summary["key"]
        total_bars = sum(r["n_bars"] for r in summary["regions"])
        print(f"{track_id} {summary['artist']} - {summary['title']}")
        print(f"  key {key['name']} ({key['camelot']}), confidence {key['confidence']:.4f} "
              f"[runner-up {key['runner_up']}]  (verify: scripts/check_keys.py)")
        print(f"  {len(summary['regions'])} region(s), {total_bars} bars")
        for region in summary["regions"]:
            print(f"    {region['start_s']:.1f}-{region['end_s']:.1f}s: "
                  f"{region['n_bars']} bars, "
                  f"{len(region['sections_16bar'])} x 16-bar blocks")
            print(f"      vocal spans: {region['vocal_spans_s'] or 'none'}")
            print(f"      bass spans:  {region['bass_spans_s'] or 'none'}")
            found = region["detected_boundaries"]
            print(f"      detected boundaries ({len(found)}): "
                  + (", ".join(f"bar {b['bar']}@{b['start_s']:.1f}s[{b['reason']}]"
                               for b in found) or "none"))
        print(f"  -> {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

"""Plan, validate and render D&B mixes (provisional profile, rules_dnb.yaml).

    python scripts/make_dnb_mix.py --dry-run             # analyze, plan and validate only
    python scripts/make_dnb_mix.py                       # render dnb1->dnb2 and dnb2->dnb1
    python scripts/make_dnb_mix.py --shift dnb1=2        # move dnb1's beat 1 two beats later

A shift can also be set for good in data/dnb_tracks.csv (beat1_shift). Existing files are
never overwritten: the script stops before rendering if any output already exists, and
shifted versions or a --tag get their own names.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config
from djmix.dnb.alignment import check_dnb_alignment
from djmix.dnb.analyze import analyze_track
from djmix.dnb.planner import make_dnb_plan
from djmix.dnb.profile import read_tracks
from djmix.dnb.validate_dnb import validate_dnb
from djmix.plan import check_spans_against_stems, save_plan, stem_regions_from_cache
from djmix.render import render_plan

PLANS_DIR = config.ROOT / "plans" / "dnb_baseline"
MIXES_DIR = config.MIXES_DIR / "dnb"
QA_DIR = config.QA_DIR / "dnb"


def parse_shifts(items, tracks):
    """Turn ["dnb1=2"] into {"dnb1": 2}, refusing unknown tracks and bad numbers."""
    shifts = {}
    for item in items:
        track_id, _, value = item.partition("=")
        if track_id not in tracks or value not in ("0", "1", "2", "3"):
            raise SystemExit(f"Bad --shift {item!r}. Use for example dnb1=2 (0 to 3).")
        shifts[track_id] = int(value)
    return shifts


def refuse_overwrite(paths):
    """Stop if any output exists. Nothing is ever overwritten."""
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise SystemExit("Not overwriting existing files (use --tag for a new name):\n  "
                         + "\n  ".join(existing))


def print_analysis(a):
    """Print one track's grid and beat 1 evidence."""
    r, b = a["grid_report"], a["beat_one"]
    print(f"\n{a['track_id']}: {a['bpm']:.2f} BPM, {r['fit_fraction']:.0%} of downbeats fit, "
          f"{r['duplicates_or_strays_removed']} removed, {r['bars_filled_in']} filled in, "
          f"audio moves {r['audio_drift_ms']} ms")
    print(f"  beat 1: position {b['best']}, {b['confidence']} confidence (gap {b['gap']}), "
          f"next best {b['runner_up']}, manual shift {a['manual_shift']}")
    for row in b["positions"]:
        print(f"    position {row['position']}: kick {row['kick']:.2f}  snare "
              f"{row['snare']:.2f}  sections {row['sections']:.2f}  -> {row['score']:.2f}")
    print(f"  phrases start at bar {a['phrase_origin_bar']}, drops at bars {a['drops_bar']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", nargs=2, action="append", metavar=("OUTGOING", "INCOMING"))
    parser.add_argument("--shift", nargs="*", default=[], metavar="TRACK=BEATS")
    parser.add_argument("--tag", default="", help="extra text in the output names")
    parser.add_argument("--dry-run", action="store_true", help="write nothing")
    args = parser.parse_args()

    tracks = read_tracks()
    shifts = parse_shifts(args.shift, tracks)
    pairs = args.pair or [("dnb1", "dnb2"), ("dnb2", "dnb1")]
    used = sorted({t for pair in pairs for t in pair})
    unknown = [t for t in used if t not in tracks]
    if unknown:
        raise SystemExit(f"Not in data/dnb_tracks.csv: {', '.join(unknown)}")
    shift = {t: shifts.get(t, tracks[t]["beat1_shift"]) for t in used}

    tag = "".join(f"_{t}shift{shift[t]}" for t in used if shift[t])
    tag += f"_{args.tag}" if args.tag else ""
    names = [f"{o}_to_{i}_dnb_baseline{tag}" for o, i in pairs]
    outputs = {n: (PLANS_DIR / f"{n}.json", MIXES_DIR / f"{n}.wav", QA_DIR / f"{n}.json")
               for n in names}
    if not args.dry_run:
        refuse_overwrite([p for group in outputs.values() for p in group])

    # Two tracks at a time: the slow parts release Python's lock.
    with ThreadPoolExecutor(2) as pool:
        results = pool.map(lambda t: analyze_track(t, tracks[t]["wav"], shift[t]), used)
        analyses = dict(zip(used, results))
    for a in analyses.values():
        print_analysis(a)

    failed = False
    for (out_id, in_id), name in zip(pairs, names):
        print(f"\n=== {name} ===")
        plan = make_dnb_plan(analyses[out_id], analyses[in_id], tracks)
        errors, warnings = validate_dnb(plan, analyses)
        errors += check_spans_against_stems(plan, stem_regions_from_cache([out_id, in_id]))
        print(f"  {plan['rationale']}")
        for role in ("outgoing", "incoming"):
            side = plan[role]
            print(f"  {role}: {side['track_id']} cue bar {side['cue_downbeat_index']} = "
                  f"{side['cue_s']:.2f} s, {side['lufs']} LUFS, gain {side['level_gain']}")
        for message in warnings:
            print(f"  WARNING: {message}")
        if errors:
            failed = True
            print("  INVALID, not rendered:")
            for message in errors:
                print(f"    - {message}")
            continue
        print("  VALID (0 errors)")
        if args.dry_run:
            continue

        plan_path, mix_path, qa_path = outputs[name]
        for path in (plan_path, mix_path, qa_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        save_plan(plan, plan_path)
        result = render_plan(plan, out_path=mix_path)
        alignment = check_dnb_alignment(plan, result)
        qa_path.write_text(json.dumps({
            "warnings": warnings, "alignment": alignment,
            "render": {k: v for k, v in result.items() if not k.startswith("_")},
            "tracks": {t: {k: analyses[t][k] for k in
                           ("bpm", "grid_report", "beat_one", "manual_shift",
                            "kick_offset_ms", "phrase_origin_bar", "phrase_support",
                            "drops_bar")} for t in (out_id, in_id)},
        }, indent=2), encoding="utf-8")
        print(f"  {result['duration_s']} s, peak {result['peak_after_normalise_dbfs']} dBFS")
        print(f"  alignment {alignment['verdict']}: {alignment}")
        print(f"  wrote {mix_path}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Write a rule-based baseline transition plan for one pair, or for all v0 pairs.

    python scripts/make_plan.py --all
    python scripts/make_plan.py --pair t01 t02
    python scripts/make_plan.py --all --check     # also print cue times vs downbeats

Plans are written to plans/baseline/<outgoing>_to_<incoming>.json.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from djmix import config
from djmix.analyze.beats import get_beats
from djmix.plan import (check_plan_shape, check_span_in_one_region,
                        check_spans_against_stems, required_span, save_plan,
                        stem_regions_from_cache, stem_region_spans)
from djmix.planners.baseline import make_baseline_plan

PLANS_DIR = config.ROOT / "plans" / "baseline"


def read_tracks():
    """Return {track_id: {"wav": Path, "row": csv row}} for every track in tracks.csv."""
    tracks = {}
    with config.TRACKS_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            wav = config.TRACKS_WAV_DIR / (Path(row["filename"]).stem + ".wav")
            tracks[row["track_id"]] = {"wav": wav, "row": row}
    return tracks


def validate(plan):
    """Run every check available at step 2. Returns a list of plain-language errors."""
    errors = list(check_plan_shape(plan))

    track_ids = [plan["outgoing"]["track_id"], plan["incoming"]["track_id"]]
    errors += check_spans_against_stems(plan, stem_regions_from_cache(track_ids))

    # The span must also sit inside ONE region, not straddle the gap between two.
    for role in ("outgoing", "incoming"):
        problem = check_span_in_one_region(plan, role)
        if problem:
            errors.append(problem)
    return errors


def print_cue_check(plan, tracks):
    """Print each cue time next to the nearest downbeat, so it can be checked by hand."""
    print("  cue points vs the track's own downbeat list:")
    for role in ("outgoing", "incoming"):
        track_id = plan[role]["track_id"]
        _, downbeats = get_beats(tracks[track_id]["wav"], track_id=track_id)
        cue = plan[role]["cue_s"]
        index = int(np.argmin(np.abs(downbeats - cue)))
        nearest = float(downbeats[index])
        start, end = required_span(plan, role)
        spans = ", ".join(f"{s:.1f}-{e:.1f}" for s, e in stem_region_spans(track_id))
        print(f"    {role:<8} {track_id}  cue {cue:>8.3f}s  "
              f"nearest downbeat #{index} = {nearest:>8.3f}s  "
              f"diff {abs(cue - nearest) * 1000:>6.2f} ms"
              f"{'  ON A DOWNBEAT' if abs(cue - nearest) < 1e-6 else '  *** OFF GRID ***'}")
        print(f"    {'':<8} needs {start:.2f}-{end:.2f}s | stem regions: {spans}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="every pair in config.V0_PAIRS")
    group.add_argument("--pair", nargs=2, metavar=("OUTGOING", "INCOMING"))
    parser.add_argument("--bars", type=int, default=None,
                        help=f"transition length in bars {list(config.ALLOWED_LENGTHS_BARS)}")
    parser.add_argument("--check", action="store_true",
                        help="print cue times next to the nearest downbeat")
    args = parser.parse_args()

    pairs = config.V0_PAIRS if args.all else [tuple(args.pair)]
    tracks = read_tracks()

    failures = 0
    for outgoing_id, incoming_id in pairs:
        print(f"\n=== {outgoing_id} -> {incoming_id} ===")
        try:
            plan = make_baseline_plan(outgoing_id, incoming_id, tracks, length_bars=args.bars)
        except (ValueError, KeyError) as error:
            print(f"  FAILED: {error}")
            failures += 1
            continue

        errors = validate(plan)
        if errors:
            failures += 1
            print(f"  INVALID ({len(errors)} problem(s)):")
            for message in errors:
                print(f"    - {message}")
            continue

        path = save_plan(plan, PLANS_DIR / f"{outgoing_id}_to_{incoming_id}.json")
        out, inc, tr = plan["outgoing"], plan["incoming"], plan["transition"]
        print(f"  valid. {tr['length_bars']} bars, gap {tr['tempo_gap_pct']:.2f}%, "
              f"stretch {inc['time_stretch_ratio']:.4f}x")
        print(f"  {outgoing_id}: cue {out['cue_s']:.3f}s  {out['lufs']:.2f} LUFS  "
              f"gain {out['level_gain']:.4f}")
        print(f"  {incoming_id}: cue {inc['cue_s']:.3f}s  {inc['lufs']:.2f} LUFS  "
              f"gain {inc['level_gain']:.4f}")
        if args.check:
            print_cue_check(plan, tracks)
        print(f"  -> {path.relative_to(config.ROOT)}")

    print()
    if failures:
        print(f"{failures} of {len(pairs)} pair(s) did not produce a valid plan.")
        sys.exit(1)
    print(f"All {len(pairs)} plan(s) written to {PLANS_DIR.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

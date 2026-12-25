"""Render transition plans from plans/baseline/ into outputs/mixes/.

    python scripts/render_plan.py --all
    python scripts/render_plan.py --plan plans/baseline/t01_to_t02.json

Also runs the beat alignment check on every render and writes outputs/qa/alignment.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config
from djmix.analyze.beats import get_beats
from djmix.plan import load_plan
from djmix.render import check_alignment, render_plan

PLANS_DIR = config.ROOT / "plans" / "baseline"
ALIGNMENT_CSV = config.QA_DIR / "alignment.csv"


def downbeats_for(plan):
    """Load the cached downbeats for both tracks in a plan."""
    result = {}
    for role in ("outgoing", "incoming"):
        track_id = plan[role]["track_id"]
        wav = config.ROOT / plan[role]["wav"]
        _, downbeats = get_beats(wav, track_id=track_id)
        result[track_id] = downbeats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="every plan in plans/baseline/")
    group.add_argument("--plan", help="one plan JSON file")
    group.add_argument("--dir", help="every plan in this folder, e.g. plans/llm")
    parser.add_argument("--csv", default=None,
                        help="where to write the alignment table "
                             "(default outputs/qa/alignment.csv)")
    args = parser.parse_args()

    if args.all:
        paths = sorted(PLANS_DIR.glob("*.json"))
        if not paths:
            raise SystemExit(f"No plans in {PLANS_DIR}. Run: python scripts/make_plan.py --all")
    elif args.dir:
        paths = sorted(Path(args.dir).glob("*.json"))
        if not paths:
            raise SystemExit(f"No plans in {args.dir}.")
    else:
        paths = [Path(args.plan)]
    csv_path = Path(args.csv) if args.csv else ALIGNMENT_CSV

    config.MIXES_DIR.mkdir(parents=True, exist_ok=True)
    config.QA_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in paths:
        plan = load_plan(path)
        pair = plan["pair"]
        print(f"\n=== {pair} ({plan['planner']}) ===")

        label = plan.get("attempted_planner") or plan["planner"]
        out_path = config.MIXES_DIR / f"{pair}_{label}.wav"
        result = render_plan(plan, out_path=out_path)

        print(f"  {result['duration_s']:.2f}s, {result['total_bars']} bars, "
              f"stretch {result['time_stretch_ratio']:.6f}x "
              f"(high_quality={result['time_stretch_high_quality']})")
        print(f"  peak before normalise {result['peak_before_normalise']:.4f}  ->  "
              f"gain {result['normalise_gain']:.6f} ({result['normalise_gain_db']:+.2f} dB)  ->  "
              f"peak {result['peak_after_normalise_dbfs']:.3f} dBFS")

        alignment = check_alignment(plan, result, downbeats_for(plan))
        print(f"  alignment: predicted drift {alignment['predicted_drift_ms']} ms | "
              f"measured drift {alignment['measured_drift_ms']} ms | "
              f"constant offset {alignment['measured_offset_ms']} ms "
              f"(confidence {alignment['confidence_first']}/{alignment['confidence_second']})")
        print(f"  -> {alignment['verdict']}: {alignment['reason']}")
        print(f"  wrote {out_path.relative_to(config.ROOT)}")

        rows.append({
            "pair": pair,
            "planner": plan["planner"],
            "fallback": plan.get("fallback", False),
            "stretch_ratio": result["time_stretch_ratio"],
            "predicted_drift_ms": alignment["predicted_drift_ms"],
            "measured_drift_ms": alignment["measured_drift_ms"],
            "measured_offset_ms": alignment["measured_offset_ms"],
            "disagreement_ms": alignment["disagreement_ms"],
            "predicted_max_ms": alignment["predicted_max_ms"],
            "measured_first_half_ms": alignment["measured_first_half_ms"],
            "measured_second_half_ms": alignment["measured_second_half_ms"],
            "confidence_first": alignment["confidence_first"],
            "confidence_second": alignment["confidence_second"],
            "verdict": alignment["verdict"],
            "peak_before_normalise": result["peak_before_normalise"],
            "normalise_gain": result["normalise_gain"],
            "normalise_gain_db": result["normalise_gain_db"],
            "output_dbfs": result["peak_after_normalise_dbfs"],
            "duration_s": result["duration_s"],
            "reason": alignment["reason"],
        })

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {csv_path.relative_to(config.ROOT)}")

    for verdict in ("FAIL", "CHECK BY EAR", "WARN"):
        affected = [r["pair"] for r in rows if r["verdict"] == verdict]
        if affected:
            print(f"{verdict}: {', '.join(affected)}")


if __name__ == "__main__":
    main()

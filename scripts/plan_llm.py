"""Plan every v0 pair with the LLM planner, saving plans to plans/llm/.

    python scripts/plan_llm.py --all
    python scripts/plan_llm.py --pair t01 t02

Every call is logged to outputs/qa/llm_log.csv. The API key is never logged.
If LLM_ENABLED is false or no key is set, the baseline plan is used instead and the
reason is recorded, without any API call being made.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config
from djmix.analyze.beats import get_beats
from djmix.llm import llm_enabled, model_name
from djmix.plan import save_plan
from djmix.planners.llm_planner import plan_with_llm

PLANS_DIR = config.ROOT / "plans" / "llm"
FEATURES_DIR = config.ROOT / "outputs" / "features"
LOG_CSV = config.QA_DIR / "llm_log.csv"

LOG_FIELDS = ["pair", "attempt", "model", "reasoning_effort", "latency_s",
              "input_tokens", "output_tokens", "reasoning_tokens",
              "estimated_cost_usd", "validator_errors", "outcome"]


def read_tracks():
    with config.TRACKS_CSV.open(encoding="utf-8", newline="") as f:
        return {row["track_id"]: {"wav": config.TRACKS_WAV_DIR /
                                  (Path(row["filename"]).stem + ".wav"), "row": row}
                for row in csv.DictReader(f)}


def load_features(track_ids):
    features = {}
    for track_id in track_ids:
        path = FEATURES_DIR / f"{track_id}.json"
        if not path.exists():
            raise SystemExit(
                f"{path} is missing. Run: python scripts/make_features.py --all")
        features[track_id] = json.loads(path.read_text())
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--pair", nargs=2, metavar=("OUTGOING", "INCOMING"))
    args = parser.parse_args()

    pairs = config.V0_PAIRS if args.all else [tuple(args.pair)]
    tracks = read_tracks()
    track_ids = sorted({t for pair in pairs for t in pair})
    features = load_features(track_ids)

    downbeats = {}
    for track_id in track_ids:
        _, d = get_beats(tracks[track_id]["wav"], track_id=track_id)
        downbeats[track_id] = d

    enabled = llm_enabled()
    print(f"LLM enabled: {enabled} | model: {model_name()} | "
          f"reasoning effort: {config.LLM_REASONING_EFFORT} | "
          f"timeout {config.LLM_TIMEOUT_S:.0f}s | max {config.LLM_MAX_ATTEMPTS} attempts")
    if not enabled:
        print("No API call will be made; every pair falls back to the baseline.")

    all_attempts = []
    for outgoing_id, incoming_id in pairs:
        print(f"\n=== {outgoing_id} -> {incoming_id} ===")
        plan, attempts = plan_with_llm(outgoing_id, incoming_id, tracks, features,
                                       downbeats)
        all_attempts.extend(attempts)

        for record in attempts:
            cost = record["estimated_cost_usd"]
            print(f"  attempt {record['attempt']}: {record['outcome']}"
                  f"  {record['latency_s']}s"
                  f"  in {record['input_tokens']} / out {record['output_tokens']}"
                  f" (reasoning {record['reasoning_tokens']})"
                  f"  ~${cost if cost is not None else '?'}")
            if record["validator_errors"]:
                print(f"      {record['validator_errors'][:220]}")

        path = save_plan(plan, PLANS_DIR / f"{outgoing_id}_to_{incoming_id}.json")
        if plan.get("fallback"):
            print(f"  FALLBACK to baseline: {plan.get('fallback_reason')}")
        else:
            decision = plan["llm_decision"]
            print(f"  LLM plan accepted on attempt {plan.get('llm_attempts')}: "
                  f"cues {decision['outgoing_cue_downbeat']} -> "
                  f"{decision['incoming_cue_downbeat']}, "
                  f"{decision['length_bars']} bars, bass swap at bar "
                  f"{decision['bass_swap_bar']}, vocal handover at bar "
                  f"{decision['vocal_handover_bar']}")
            print(f"  rationale: {plan['rationale'][:300]}")
        print(f"  -> {path.relative_to(config.ROOT)}")

    config.QA_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for record in all_attempts:
            writer.writerow({k: record.get(k, "") for k in LOG_FIELDS})

    total = sum(r["estimated_cost_usd"] or 0 for r in all_attempts)
    print(f"\n{len(all_attempts)} call(s). Estimated total cost ~${total:.4f} "
          "(an estimate from hand-entered prices, not a bill).")
    print(f"Wrote {LOG_CSV.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

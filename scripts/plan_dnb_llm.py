"""Plan the D&B mixes with the LLM, then render and compare them with the baseline.

    python scripts/plan_dnb_llm.py                      # cost estimate only, NO API call
    python scripts/plan_dnb_llm.py --show-prompt        # also print the exact prompts
    python scripts/plan_dnb_llm.py --pay-up-to 0.70     # PAID: make the calls, save plans
    python scripts/plan_dnb_llm.py --render             # no call: render and compare plans

--pay-up-to is the only option that calls the API. It refuses to start when the most the
run could cost is above the limit you give. Nothing is ever overwritten.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv

from djmix import config
from djmix.dnb.alignment import check_dnb_alignment
from djmix.dnb.analyze import analyze_track
from djmix.dnb.compare import compare
from djmix.dnb.llm_planner import (SYSTEM_PROMPT, build_prompt, decision_schema,
                                   plan_with_llm)
from djmix.dnb.profile import PROFILE, read_tracks
from djmix.dnb.validate_dnb import validate_dnb
from djmix.llm import estimate_cost_usd, model_name
from djmix.plan import load_plan, save_plan
from djmix.render import render_plan

PAIRS = [("dnb1", "dnb2"), ("dnb2", "dnb1")]
PLANS_DIR = config.ROOT / "plans" / "dnb_llm"
BASELINE_DIR = config.ROOT / "plans" / "dnb_rolling"
MIXES_DIR = config.MIXES_DIR / "dnb"
QA_DIR = config.QA_DIR / "dnb"
CALL_LOG = QA_DIR / "llm_calls.jsonl"

# Measured on the logged house calls: their prompts hold about this many characters per
# token. Output is taken from the largest of those three calls.
CHARS_PER_TOKEN = 2.0
TYPICAL_OUTPUT_TOKENS = 1100


def refuse_overwrite(paths):
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise SystemExit("Not overwriting existing files:\n  " + "\n  ".join(existing))


def estimate(analyses, tracks, pairs=PAIRS):
    """Return (typical USD, most it could cost USD, lines to print)."""
    attempts, cap = PROFILE["llm"]["max_attempts"], PROFILE["llm"]["max_output_tokens"]
    typical, most, lines = 0.0, 0.0, []
    for out_id, in_id in pairs:
        a, b = analyses[out_id], analyses[in_id]
        size = len((SYSTEM_PROMPT + build_prompt(a, b, tracks)
                    + json.dumps(decision_schema(a, b))).encode("utf-8"))
        tokens = int(size / CHARS_PER_TOKEN)
        one = estimate_cost_usd(tokens, TYPICAL_OUTPUT_TOKENS, model_name())
        # A token is never smaller than one byte, so size is a true upper limit. A retry
        # also carries the previous answer and its errors.
        ceiling = estimate_cost_usd(size + cap + 4000, cap, model_name())
        if one is None:
            raise SystemExit(f"No price for {model_name()} in config.py, so the cost cannot "
                             "be estimated and no call will be made.")
        typical, most = typical + one, most + attempts * ceiling
        lines.append(f"  {out_id} -> {in_id}: about {tokens} tokens in, "
                     f"{TYPICAL_OUTPUT_TOKENS} out, ~${one:.4f} per call")
    return typical, most, lines


def fallback_path(name, folder=None):
    """The first free name_FALLBACK<n>.json, so a fallback never blocks a new attempt."""
    folder, number = folder or PLANS_DIR, 1
    while (folder / f"{name}_FALLBACK{number}.json").exists():
        number += 1
    return folder / f"{name}_FALLBACK{number}.json"


def save_call(record, path=None):
    """Add one paid call to the log, at once, so its cost is never lost."""
    path = path or CALL_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def make_plans(analyses, tracks, pairs=PAIRS):
    """PAID. Ask the model for every pair that has no LLM plan yet; save each at once."""
    # The project's key lives only in .env. Without override=True, an OPENAI_API_KEY set in
    # Windows wins over it, which is why the first paid run was refused (error 401).
    load_dotenv(config.ROOT / ".env", override=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    def log(record):
        save_call(record)
        cost = record["estimated_cost_usd"]
        print(f"  attempt {record['attempt']}: {record['outcome']}, {record['latency_s']} s, "
              f"{record['input_tokens']} in / {record['output_tokens']} out, "
              + (f"~${cost:.4f}" if cost is not None else "cost unknown"))
        for message in record["errors"]:
            print(f"    - {message}")

    spent, unknown = 0.0, 0
    for out_id, in_id in pairs:
        name = f"{out_id}_to_{in_id}_dnb_llm"
        path = PLANS_DIR / f"{name}.json"
        print(f"\n=== {out_id} -> {in_id} ===")
        if path.exists():
            print(f"  already planned, not called again: {path}")
            continue
        plan, attempts = plan_with_llm(analyses[out_id], analyses[in_id], tracks,
                                       on_attempt=log)
        path = fallback_path(name) if plan["fallback"] else path
        path.parent.mkdir(parents=True, exist_ok=True)
        save_plan(plan, path)
        spent += sum(r["estimated_cost_usd"] or 0 for r in attempts)
        unknown += sum(r["estimated_cost_usd"] is None for r in attempts)
        if plan["fallback"]:
            print(f"  *** FALLBACK TO THE FIRST BASELINE: {plan['fallback_reason']} ***")
        else:
            print(f"  LLM plan VALID on attempt {plan['llm_attempts']}")
            for name, value in plan["llm_decision"].items():
                print(f"    {name}: {value}")
        print(f"  wrote {path}")
    print(f"\nEstimated spend ~${spent:.4f}" +
          (f", plus {unknown} call(s) with unknown cost" if unknown else ""))


def render_and_compare(analyses, render=True, pairs=PAIRS):
    """Render the saved LLM plans under new names and write the comparison. No API call.

    With render=False only the comparison is written, for LLM mixes that already exist.
    """
    names = [f"{o}_to_{i}_dnb_llm" for o, i in pairs]
    # Other pairs get a report named after their tracks. llm_vs_baseline.md: first baseline.
    extra = "" if pairs == PAIRS else "_" + "_".join(sorted({t for p in pairs for t in p}))
    report_path = QA_DIR / f"llm_vs_rolling{extra}.md"
    mix_files = [p for n in names for p in (MIXES_DIR / f"{n}.wav", QA_DIR / f"{n}.json")]
    refuse_overwrite([report_path] + (mix_files if render else []))
    if not any((PLANS_DIR / f"{n}.json").exists() for n in names):
        raise SystemExit("No accepted LLM plan to render. Fallbacks equal the first baseline.")
    report = ["# D&B: LLM plans against the baseline\n"]
    for (out_id, in_id), name in zip(pairs, names):
        report.append(f"\n## {out_id} to {in_id}\n")
        if not (PLANS_DIR / f"{name}.json").exists():
            report.append("**FALLBACK:** no LLM plan was accepted, so nothing was rendered; "
                          "it would equal the first baseline. The reason is in the FALLBACK file.\n")
            continue
        plan = load_plan(PLANS_DIR / f"{name}.json")
        errors, warnings = validate_dnb(plan, analyses)
        if errors:
            raise SystemExit(f"{name} is not valid: {errors}")
        baseline_path = BASELINE_DIR / f"{out_id}_to_{in_id}_dnb_rolling.json"
        baseline = load_plan(baseline_path) if baseline_path.exists() else None
        if baseline is None:
            report.append("There is no baseline plan for this pair to compare with.\n")
        rows = compare(plan, baseline, analyses)
        report += ["| | Baseline | LLM | |", "|---|---|---|---|"]
        report += [f"| {k} | {b} | {l} | {same} |" for k, b, l, same in rows]
        report.append("\nThe model's reasons (its own words, not checked facts):\n")
        report += [f"- {k}: {v}" for k, v in plan["llm_decision"].items() if "reason" in k]
        if not render:
            report += [""] + [f"- Baseline breaks a rule: {e}"
                              for e in (validate_dnb(baseline, analyses)[0] if baseline else [])]
            continue

        result = render_plan(plan, out_path=MIXES_DIR / f"{name}.wav")
        alignment = check_dnb_alignment(plan, result)
        report.append(f"\nAlignment: {alignment['verdict']}, kicks "
                      f"{alignment['kick_difference_ms']} ms apart. Length "
                      f"{result['duration_s']} s, peak "
                      f"{result['peak_after_normalise_dbfs']} dBFS.\n")
        report += [f"- Warning: {w}" for w in warnings]
        (QA_DIR / f"{name}.json").write_text(json.dumps({
            "warnings": warnings, "alignment": alignment,
            "render": {k: v for k, v in result.items() if not k.startswith("_")},
        }, indent=2), encoding="utf-8")
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nWrote {report_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pay-up-to", type=float, metavar="USD",
                       help="make the PAID calls if they cannot cost more than this")
    group.add_argument("--render", action="store_true", help="render the saved LLM plans")
    group.add_argument("--compare", action="store_true",
                       help="only write the comparison with the baseline")
    parser.add_argument("--pair", nargs=2, action="append", metavar=("OUTGOING", "INCOMING"),
                        help="plan these pairs instead of dnb1 and dnb2")
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()

    pairs = [tuple(p) for p in args.pair] if args.pair else PAIRS
    tracks = read_tracks()
    used = sorted({t for pair in pairs for t in pair})
    with ThreadPoolExecutor(2) as pool:
        analyses = dict(zip(used, pool.map(
            lambda t: analyze_track(t, tracks[t]["wav"], tracks[t]["beat1_shift"],
                                    tracks[t].get("phrase_start_s")), used)))
    if args.render or args.compare:
        render_and_compare(analyses, args.render, pairs)
        return

    if args.show_prompt:
        print("SYSTEM:\n" + SYSTEM_PROMPT)
        for out_id, in_id in pairs:
            print("\nUSER:\n" + build_prompt(analyses[out_id], analyses[in_id], tracks))
    typical, most, lines = estimate(analyses, tracks, pairs)
    print(f"\nModel {model_name()}, up to {PROFILE['llm']['max_attempts']} calls per pair")
    print("\n".join(lines))
    print(f"  Typical, all accepted first time ({len(pairs)} calls): ~${typical:.3f}")
    print(f"  Most it could cost (every call used, longest answers): ${most:.2f}")
    print("  Prices are the hand-entered ones in config.py, not a bill.")
    if args.pay_up_to is None:
        print("No API call was made.")
        return
    if most > args.pay_up_to:
        raise SystemExit(f"Stopped before any call: this run could cost ${most:.2f}, above "
                         f"your limit of ${args.pay_up_to:.2f}.")
    make_plans(analyses, tracks, pairs)


if __name__ == "__main__":
    main()

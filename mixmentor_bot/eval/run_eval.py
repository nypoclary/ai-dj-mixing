"""Evaluation.
Part A: every test question in all three modes, compared with the expected route.
Part B: the validator must PASS the baseline plan and REJECT every known-bad plan.

Usage:  python eval/run_eval.py      (writes eval/results.md and eval/results.csv)
"""
import csv, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from mixmentor.bot import MixMentorBot, MODES
from mixmentor.validator import validate

def main():
    bot = MixMentorBot(backend="extractive")
    rows = list(csv.DictReader(open(os.path.join(HERE, "test_questions.csv"), encoding="utf-8")))
    out, score = [], {m: 0 for m in MODES}
    for r in rows:
        for m in MODES:
            res = bot.answer(r["question"], m)
            ok = res["behavior"] == r[f"expect_{m}"]
            score[m] += ok
            out.append({"id": r["id"], "category": r["category"], "mode": m, "question": r["question"],
                        "expected": r[f"expect_{m}"], "got": res["behavior"], "pass": ok,
                        "rel": res["debug"].get("rel", ""), "cov": res["debug"].get("cov", ""),
                        "answer": res["answer"].replace("\n", " | ")})
    with open(os.path.join(HERE, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

    # Part B: validator
    vrows = []
    good = json.load(open(os.path.join(HERE, "good_plan_T06_T07.json"), encoding="utf-8"))
    g = validate(good, bot.tracks)
    vrows.append(("good_plan_T06_T07.json", "valid", "VALID" if g["valid"] else "INVALID", g["valid"]))
    for path in sorted(glob.glob(os.path.join(HERE, "bad_plans", "*.json"))):
        p = json.load(open(path, encoding="utf-8"))
        v = validate(p, bot.tracks)
        failed = [c["rule"] for c in v["checks"] if not c["pass"]]
        ok = (not v["valid"]) and p.get("_expect_fail") in failed
        vrows.append((os.path.basename(path), "fails: " + p.get("_expect_fail", "?"),
                      "INVALID: " + "; ".join(failed) if failed else "VALID", ok))
    vpass = sum(x[3] for x in vrows)

    n = len(rows)
    md = ["# MixMentor evaluation results", "",
          f"Backend: {bot.backend} (offline). {len(bot.r.chunks)} chunks from {len(bot.r.docs)} documents, "
          f"{len(bot.tracks)} tracks.", "", "## A. Routing pass rate by mode", "",
          "| Mode | Passed | Rate |", "|---|---|---|"]
    for m in MODES:
        md.append(f"| {m} | {score[m]}/{n} | {score[m] / n:.0%} |")
    md += ["", f"## B. Validator: {vpass}/{len(vrows)} correct", "",
           "| Plan file | Expected | Validator result | Correct |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | {'yes' if d else 'NO'} |" for a, b, c, d in vrows]
    md += ["", "## Route per question", "", "| ID | Category | Question | Strict | Labeled | Open |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        cells = []
        for m in MODES:
            o = next(x for x in out if x["id"] == r["id"] and x["mode"] == m)
            cells.append(o["got"] + ("" if o["pass"] else " ✗"))
        md.append(f"| {r['id']} | {r['category']} | {r['question']} | " + " | ".join(cells) + " |")
    md += ["", "✗ = route differs from the expected route in test_questions.csv."]
    open(os.path.join(HERE, "results.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:11]))
    print(f"\nValidator: {vpass}/{len(vrows)} plans judged correctly")
    print("Full results: eval/results.md and eval/results.csv")

if __name__ == "__main__":
    main()

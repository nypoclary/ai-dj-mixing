"""Render the naive D&B mixes, using the same definition of "naive" as the house version.

    python scripts/render_dnb_naive.py                    # every D&B pair with a baseline
    python scripts/render_dnb_naive.py --pair dnb1 dnb2   # one pair

All the audio work is done by render_naive() in scripts/render_naive.py, unchanged: full
mixes instead of stems, one straight crossfade, no level matching, and the baseline plan's
cues, length and stretch. The
first naive mixes (..._dnb_naive.wav) used the first baseline and are kept. This script only picks the D&B plans and the new file names.
Nothing is ever overwritten.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from djmix import config
from djmix.plan import load_plan
from render_naive import render_naive

PLANS_DIR = config.ROOT / "plans" / "dnb_rolling"
MIXES_DIR = config.MIXES_DIR / "dnb"
QA_DIR = config.QA_DIR / "dnb"


def refuse_overwrite(paths):
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise SystemExit("Not overwriting existing files:\n  " + "\n  ".join(existing))


def render_pair(plan_path, mixes_dir=None, qa_dir=None):
    """Render one naive mix and save a small results file. Refuses to overwrite either."""
    mixes_dir, qa_dir = mixes_dir or MIXES_DIR, qa_dir or QA_DIR
    plan = load_plan(plan_path)
    name = f"{plan['pair']}_dnb_rolling_naive"
    refuse_overwrite([mixes_dir / f"{name}.wav", qa_dir / f"{name}.json"])
    result = render_naive(plan, mixes_dir / f"{name}.wav")
    record = {"planner": "naive", "based_on_plan": plan_path.name, "render": result}
    (qa_dir / f"{name}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", nargs=2, metavar=("OUTGOING", "INCOMING"))
    args = parser.parse_args(argv)

    if args.pair:
        plans = [PLANS_DIR / f"{args.pair[0]}_to_{args.pair[1]}_dnb_rolling.json"]
    else:
        plans = sorted(PLANS_DIR.glob("*_dnb_rolling.json"))
    missing = [str(p) for p in plans if not p.exists()]
    if missing or not plans:
        raise SystemExit("No baseline plan found: " + (", ".join(missing) or str(PLANS_DIR)))

    names = [f"{p.stem}_naive" for p in plans]
    refuse_overwrite([MIXES_DIR / f"{n}.wav" for n in names]
                     + [QA_DIR / f"{n}.json" for n in names])
    MIXES_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        for result in pool.map(render_pair, plans):
            print(f"{result['pair']}: {result['duration_s']} s, "
                  f"peak {result['peak_after_normalise_dbfs']} dBFS")
            print(f"  wrote {result['out_path']}")


if __name__ == "__main__":
    main()

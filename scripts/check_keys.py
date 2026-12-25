"""Compare the detected keys against published ones, and show what it costs.

    python scripts/check_keys.py

Reads the detected key from outputs/features/<track>.json and the published key from
data/key_reference.csv, then reports accuracy and recomputes the clash table both ways.

WHAT COUNTS AS CORRECT. An exact match, or the relative major/minor. Two keys are
relatives when they share a Camelot NUMBER (8A and 8B, for instance): they contain the
same notes, and chroma-based detection genuinely cannot separate them, because the
evidence it looks at is the same for both. Counting that as correct measures what the
method can actually be asked to do.

A PARALLEL major/minor (E major against E minor) is NOT the same thing and is NOT
counted as correct. Those share a tonic but differ in three of their seven notes, so the
chroma really is different and getting it wrong is a real error.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config
from djmix.analyze.key import (are_parallels, are_relatives, clash_score,
                              keys_are_compatible)

REFERENCE_CSV = config.ROOT / "data" / "key_reference.csv"
FEATURES_DIR = config.ROOT / "outputs" / "features"


def read_reference():
    with REFERENCE_CSV.open(encoding="utf-8", newline="") as f:
        return {row["track_id"]: row for row in csv.DictReader(f)}


def read_detected():
    detected = {}
    for path in sorted(FEATURES_DIR.glob("*.json")):
        summary = json.loads(path.read_text())
        detected[summary["track_id"]] = summary["key"]
    return detected


def classify(detected, reference_row):
    """Return (verdict, explanation) for one track."""
    detected_camelot = detected["camelot"]
    reference_camelot = reference_row["reference_camelot"]

    if detected_camelot == reference_camelot:
        return "EXACT", "detected key matches the published key"

    if are_relatives(detected_camelot, reference_camelot):
        return "RELATIVE", ("detected the relative major/minor, which shares the same "
                           "notes; chroma cannot separate these")

    alternative = reference_row.get("alternative_camelot", "").strip()
    if alternative and detected_camelot == alternative:
        return "EXACT", "matches the alternative key listed by the sources"
    if alternative and are_relatives(detected_camelot, alternative):
        return "RELATIVE", "relative of the alternative key listed by the sources"

    if are_parallels(detected["name"], reference_row["reference_key"]):
        return "PARALLEL ERROR", ("detected the PARALLEL major/minor: same tonic, "
                                  "different mode. These differ in three of seven notes, "
                                  "so this is a real detection error, not an ambiguity")

    return "WRONG", "detected key is neither the published key nor its relative"


def main():
    reference = read_reference()
    detected = read_detected()
    if not detected:
        raise SystemExit(f"No feature summaries in {FEATURES_DIR}. "
                         "Run: python scripts/make_features.py --all")

    print("KEY VERIFICATION: detected against published\n")
    header = (f"{'track':<6} {'detected':<12} {'ref':<12} {'det':<5} {'ref':<5} "
              f"{'conf':<8} {'srcs':<5} verdict")
    print(header)
    print("-" * len(header))

    results = []
    for track_id in sorted(detected):
        if track_id not in reference:
            print(f"{track_id:<6} (no published key on file)")
            continue
        row = reference[track_id]
        verdict, explanation = classify(detected[track_id], row)
        results.append((track_id, verdict, explanation, row))
        print(f"{track_id:<6} {detected[track_id]['name']:<12} {row['reference_key']:<12} "
              f"{detected[track_id]['camelot']:<5} {row['reference_camelot']:<5} "
              f"{detected[track_id]['confidence']:<8} {row['n_sources']:<5} {verdict}")

    correct = [r for r in results if r[1] in ("EXACT", "RELATIVE")]
    print("-" * len(header))
    print(f"Accuracy: {len(correct)} of {len(results)} "
          f"({100 * len(correct) / len(results):.0f}%), counting the relative "
          "major/minor as correct.\n")

    for track_id, verdict, explanation, row in results:
        if verdict in ("PARALLEL ERROR", "WRONG"):
            print(f"FLAG  {track_id} ({row['artist']} - {row['title']}): {verdict}")
            print(f"      {explanation}")
            if int(row["n_sources"]) == 1:
                print(f"      Note: the reference is a SINGLE SOURCE "
                      f"({row['sources']}), so the published key is itself uncertain.")
            print()

    # The clash table, both ways. This is where a wrong key actually costs something.
    print("CLASH TABLE: detected keys against published keys")
    print("(clash 0 = same key, <=1 mixes cleanly; hour distance + 1 if modes differ)\n")
    head = (f"{'pair':<12} {'detected':<14} {'clash':<6} {'ok?':<5} | "
            f"{'published':<14} {'clash':<6} {'ok?':<5} agree?")
    print(head)
    print("-" * len(head))

    disagreements = 0
    for outgoing, incoming in config.V0_PAIRS:
        if outgoing not in reference or incoming not in reference:
            continue
        det_a, det_b = detected[outgoing]["camelot"], detected[incoming]["camelot"]
        ref_a = reference[outgoing]["reference_camelot"]
        ref_b = reference[incoming]["reference_camelot"]
        det_clash, ref_clash = clash_score(det_a, det_b), clash_score(ref_a, ref_b)
        det_ok, ref_ok = keys_are_compatible(det_a, det_b), keys_are_compatible(ref_a, ref_b)
        agree = "yes" if det_ok == ref_ok else "NO"
        if det_ok != ref_ok:
            disagreements += 1
        print(f"{outgoing}->{incoming:<6} {det_a + ' -> ' + det_b:<14} {det_clash:<6} "
              f"{str(det_ok):<5} | {ref_a + ' -> ' + ref_b:<14} {ref_clash:<6} "
              f"{str(ref_ok):<5} {agree}")

    print("-" * len(head))
    if disagreements:
        print(f"\n{disagreements} of {len(config.V0_PAIRS)} pairs would be judged "
              "DIFFERENTLY using the detected keys instead of the published ones.")
        print("This is why rules.yaml keeps enforce_key_clash FALSE: rejecting a plan on "
              "a key this unreliable would reject good mixes and accept bad ones.")
    else:
        print("\nThe detected keys give the same compatibility verdicts as the "
              "published ones for every pair.")

    print(f"\nenforce_key_clash is currently: "
          f"{config.RULES.get('enforce_key_clash')}")


if __name__ == "__main__":
    main()

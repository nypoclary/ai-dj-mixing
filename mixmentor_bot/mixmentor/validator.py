"""Validator: checks a transition plan against the rules in rules.py.

Works on plans from the baseline planner, from an LLM, or edited by hand.
Usage: python -m mixmentor.validator path/to/plan.json
"""
import json, sys
from .rules import MAX_STRETCH_PCT, ALLOWED_LENGTHS, PHRASE, STEMS, HARMONIC
from .tracks import load_tracks, by_id, key_relation

def _max(gg):
    return max(gg)

def validate(p, tracks=None):
    tracks = by_id(tracks or load_tracks())
    checks = []
    def add(rule, ok, detail):
        checks.append({"rule": rule, "pass": bool(ok), "detail": detail})

    try:
        a, b = tracks[p["from"]], tracks[p["to"]]
    except (KeyError, TypeError):
        add("Tracks exist in catalog", False, "from/to must be catalog IDs such as T03")
        return {"valid": False, "checks": checks}
    add("Tracks exist in catalog", True, f"{a['id']} -> {b['id']}")

    pct = abs(b["bpm"] - a["bpm"]) / a["bpm"] * 100
    add("Tempo stretch <= 6%", pct <= MAX_STRETCH_PCT, f"{pct:.1f}% ({a['bpm']} -> {b['bpm']} BPM)")

    L = p.get("length_bars")
    add("Length is 8, 16 or 32 bars", L in ALLOWED_LENGTHS, f"length = {L}")

    s = p.get("start_bar_outgoing", 0)
    add("Starts on a phrase boundary", isinstance(s, int) and s >= 1 and (s - 1) % PHRASE == 0
        and p.get("start_bar_incoming", 1) == 1, f"outgoing bar {s}, incoming bar {p.get('start_bar_incoming', 1)}")

    fits = isinstance(L, int) and isinstance(s, int) and s + L - 1 <= a["total_bars"]
    add("Fits inside the outgoing track", fits, f"bars {s}-{s + (L or 0) - 1} of {a['total_bars']}")

    steps = p.get("steps", [])
    cover, nxt = True, 1
    for st in steps:
        lo, hi = st["bars"]
        cover &= lo == nxt and hi >= lo
        nxt = hi + 1
    cover &= isinstance(L, int) and nxt - 1 == L
    add("Steps cover every bar in order", cover, f"{len(steps)} step(s)")

    gains_ok, bass_ok, vox_ok, clash_ok = True, True, True, True
    bad_bass, bad_vox, bad_clash = [], [], []
    clash = key_relation(a["key"], b["key"])[1] == "hard"
    for st in steps:
        for side in ("outgoing", "incoming"):
            for stem in STEMS:
                for v in st[side].get(stem, [0, 0]):
                    gains_ok &= isinstance(v, (int, float)) and 0 <= v <= 1
        o, i = st["outgoing"], st["incoming"]
        rng = f"{st['bars'][0]}-{st['bars'][1]}"
        if _max(o["bass"]) >= 1 and _max(i["bass"]) >= 1:
            bass_ok = False; bad_bass.append(rng)
        if _max(o["vocals"]) > 0 and _max(i["vocals"]) > 0:
            vox_ok = False; bad_vox.append(rng)
        if clash and any(_max(o[h]) > 0 for h in HARMONIC) and any(_max(i[h]) > 0 for h in HARMONIC):
            clash_ok = False; bad_clash.append(rng)
    add("Gains between 0 and 1", gains_ok, "all stem gains checked")
    add("Only one bass at full gain", bass_ok, "ok" if bass_ok else f"both basses full in bars {', '.join(bad_bass)}")
    add("No vocal overlap", vox_ok, "ok" if vox_ok else f"both vocals on in bars {', '.join(bad_vox)}")
    add("Key clash: only drums overlap", clash_ok,
        "keys compatible, rule not needed" if not clash else ("ok" if clash_ok else f"harmonic overlap in bars {', '.join(bad_clash)}"))
    return {"valid": all(c["pass"] for c in checks), "checks": checks}

if __name__ == "__main__":
    r = validate(json.load(open(sys.argv[1], encoding="utf-8")))
    for c in r["checks"]:
        print(("PASS " if c["pass"] else "FAIL ") + c["rule"] + "  (" + c["detail"] + ")")
    print("VALID" if r["valid"] else "INVALID")

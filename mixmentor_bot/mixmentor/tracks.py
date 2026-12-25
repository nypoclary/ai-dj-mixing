"""Track catalog and the rule-based baseline planner.

The planner outputs a stem-level JSON transition plan (Demucs stems:
drums, bass, other, vocals). Gains are [start, end] of each step, 0..1.
"""
import csv, os, re
from .ingest import ROOT
from .rules import BPM_RANGE, MAX_STRETCH_PCT, ALLOWED_LENGTHS, PHRASE

CATALOG = os.path.join(ROOT, "data", "tracks.csv")

def parse_ranges(s):
    if not s or s.strip().lower() == "none":
        return []
    out = []
    for part in s.split(";"):
        a, b = part.split("-")
        out.append([int(a), int(b)])
    return out

def load_tracks(path=CATALOG):
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("bpm", "energy", "total_bars", "intro_bars", "outro_bars"):
                r[k] = int(r[k])
            r["vocals"] = parse_ranges(r.pop("vocal_bars"))
            r["in_scope"] = BPM_RANGE[0] <= r["bpm"] <= BPM_RANGE[1]
            out.append(r)
    return out

def by_id(tracks):
    return {t["id"]: t for t in tracks}

def find_tracks(question, tracks):
    """Tracks mentioned in the question (by ID like T03 or by title), in order of appearance."""
    q = question.lower()
    found = []
    for t in tracks:
        pos = []
        m = re.search(r"\b" + t["id"].lower() + r"\b", q)
        if m: pos.append(m.start())
        i = q.find(t["title"].lower())
        if i >= 0: pos.append(i)
        if pos:
            found.append((min(pos), t))
    found.sort(key=lambda x: x[0])
    return [t for _, t in found]

def overlaps(ranges, lo, hi):
    return any(a <= hi and b >= lo for a, b in ranges)

def fmt_ranges(r):
    return ", ".join(f"bars {a}-{b}" for a, b in r) if r else "no vocals"

# ---------- musical relations ----------
def parse_key(k):
    return int(k[:-1]), k[-1].upper()

def key_relation(a, b):
    (na, la), (nb, lb) = parse_key(a), parse_key(b)
    step = (nb - na) % 12
    if na == nb and la == lb: return "same key", "easy"
    if la == lb and step in (1, 11): return "adjacent", "easy"
    if na == nb and la != lb: return "relative major/minor", "easy"
    if la == lb and step == 2: return "energy boost", "careful"
    if la == lb and step == 7: return "semitone lift", "careful"
    if la != lb and step in (1, 11): return "diagonal", "careful"
    return "clash", "hard"

def energy_relation(a, b):
    d = b - a
    if -2 <= d <= 2: return d, "gradual", "easy"
    if d >= 3: return d, "big jump up", "hard"
    return d, "big drop", "careful"

def tempo_pct(a, b):
    return abs(b - a) / a * 100

# ---------- suggestions ----------
RANK = {"easy": 0, "careful": 1, "hard": 2}

def suggest_next(a, tracks, n=4):
    lo, hi = a["bpm"] * (1 - MAX_STRETCH_PCT / 100), a["bpm"] * (1 + MAX_STRETCH_PCT / 100)
    out = []
    for t in tracks:
        if t["id"] == a["id"] or not t["in_scope"] or not (lo <= t["bpm"] <= hi):
            continue
        krel, klev = key_relation(a["key"], t["key"])
        d, _, elev = energy_relation(a["energy"], t["energy"])
        out.append((RANK[klev], RANK[elev], abs(d), tempo_pct(a["bpm"], t["bpm"]), t, krel))
    out.sort(key=lambda x: x[:4])
    return [(t, krel) for *_, t, krel in out[:n]], (round(lo, 1), round(hi, 1))

# ---------- planner ----------
def g(start, end):
    return [round(start, 2), round(end, 2)]

def plan(a, b):
    """Rule-based baseline planner. Returns (plan_dict or None, rejection or None)."""
    pct = tempo_pct(a["bpm"], b["bpm"])
    if pct > MAX_STRETCH_PCT:
        sugg, window = suggest_next(a, load_tracks())
        return None, {"reason": "tempo", "pct": round(pct, 1), "window": window, "suggestions": sugg}

    krel, klev = key_relation(a["key"], b["key"])
    de, elabel, elev = energy_relation(a["energy"], b["energy"])

    # Length: longest allowed length that fits the outgoing outro and the incoming intro.
    room = min(a["outro_bars"], b["intro_bars"])
    length = max([L for L in ALLOWED_LENGTHS if L <= room] or [8])
    if klev == "careful": length = min(length, 16)
    if klev == "hard" or elev == "hard": length = 8
    style = "smooth blend" if (length >= 16 and klev == "easy" and elev == "easy") else "bass swap"

    start = a["total_bars"] - a["outro_bars"] + 1          # first bar of the outgoing outro
    start -= (start - 1) % PHRASE                           # snap to phrase boundary
    end = start + length - 1
    h = length // 2

    out_v = overlaps(a["vocals"], start, end)               # outgoing vocals inside the window
    in_v = overlaps(b["vocals"], 1, length)                 # incoming vocals inside the window
    clash = klev == "hard"
    o_in = 0.5 if klev == "easy" else (0.3 if klev == "careful" else 0.0)

    # Vocals: never two at once.
    if in_v:
        ov1, ov2, iv2 = (g(1, 0) if out_v else g(0, 0)), g(0, 0), g(0, 1)
    else:
        ov1 = g(1, 0) if (out_v and clash) else (g(1, 1) if out_v else g(0, 0))
        ov2 = g(0, 0) if (clash or not out_v) else g(1, 0)
        iv2 = g(0, 0)

    steps = [
        {"bars": [1, h], "outgoing": {"drums": g(1, 1), "bass": g(1, 1), "other": g(1, 1), "vocals": ov1},
         "incoming": {"drums": g(0, 1), "bass": g(0, 0), "other": g(0, o_in), "vocals": g(0, 0)}},
        {"bars": [h + 1, length],
         "outgoing": {"drums": g(1, 0), "bass": g(0, 0), "other": g(0, 0) if clash else g(1, 0), "vocals": ov2},
         "incoming": {"drums": g(1, 1), "bass": g(1, 1), "other": g(o_in, 1), "vocals": iv2}},
    ]

    rationale = [
        f"Tempo: {b['title']} is stretched from {b['bpm']} to {a['bpm']} BPM ({pct:.1f}%), within the 6% limit.",
        f"Key: {a['key']} to {b['key']} is {krel} ({klev}).",
        f"Energy: {a['energy']} to {b['energy']} ({de:+d}, {elabel}).",
        f"Length: {length} bars, starting at bar {start} of {a['title']}, the first downbeat of its outro.",
        f"Bass swap on the downbeat of transition bar {h + 1}, so only one bass is at full level.",
    ]
    if in_v and out_v:
        rationale.append(f"Both tracks have vocals in the window ({a['title']}: {fmt_ranges(a['vocals'])}; "
                         f"{b['title']}: {fmt_ranges(b['vocals'])}). Outgoing vocals fade out in bars 1-{h}, "
                         f"then incoming vocals come in from bar {h + 1}.")
    elif in_v:
        rationale.append(f"{b['title']} has vocals early ({fmt_ranges(b['vocals'])}); they enter from bar {h + 1} "
                         f"because the outgoing track has no vocals in the window.")
    elif out_v:
        rationale.append(f"{a['title']} has vocals in its outro ({fmt_ranges(a['vocals'])}); they fade out "
                         f"{'in the first half because of the key clash' if clash else 'by the end of the transition'}, "
                         f"and the incoming track has no vocals in the window.")
    else:
        rationale.append("Neither track has vocals in the transition window.")
    if clash:
        rationale.append("Keys clash, so only drums overlap. Incoming bass and other enter only after "
                         "the outgoing harmonic stems are removed.")
    if elev == "hard":
        rationale.append("Big energy jump, so the transition is kept short (8 bars) and lands on the swap downbeat.")
    if not b["in_scope"] or not a["in_scope"]:
        rationale.append("Note: one track is outside the 120-128 BPM house scope of this system.")

    p = {"from": a["id"], "to": b["id"], "planner": "rule-based baseline", "style": style,
         "tempo": {"from_bpm": a["bpm"], "to_bpm": b["bpm"], "stretch_ratio": round(a["bpm"] / b["bpm"], 4),
                   "stretch_pct": round(pct, 1), "stretched_track": "incoming"},
         "key": {"from": a["key"], "to": b["key"], "relation": krel, "level": klev},
         "energy": {"from": a["energy"], "to": b["energy"], "delta": de, "level": elev},
         "start_bar_outgoing": start, "start_bar_incoming": 1, "length_bars": length,
         "steps": steps, "rationale": rationale}
    return p, None

def describe_step(s, prev=None):
    """Plain-language description of one plan step. prev = previous step (to detect instant cuts)."""
    lo, hi = s["bars"]
    acts = []
    for side, name in (("incoming", "incoming"), ("outgoing", "outgoing")):
        for stem in ("drums", "bass", "other", "vocals"):
            gg = s[side][stem]
            before = prev[side][stem][1] if prev else gg[0]
            if stem == "bass" and before != gg[0]:
                continue                       # reported as the bass swap below
            if before > gg[0] and gg[0] == 0:
                acts.append(f"cut {name} {stem} on bar {lo}")
            elif gg[0] < gg[1]:
                acts.append(f"bring in {name} {stem}" + ("" if gg[1] == 1 else f" to {int(gg[1] * 100)}%"))
            elif gg[0] > gg[1]:
                acts.append(f"fade out {name} {stem}")
    ob = prev["outgoing"]["bass"][1] if prev else 1
    if ob == 1 and s["outgoing"]["bass"][0] == 0 and s["incoming"]["bass"][0] == 1:
        acts.insert(0, f"bass swap on bar {lo} (outgoing bass off, incoming bass on)")
    return f"Bars {lo}-{hi}: " + ("; ".join(acts) if acts else "hold all stems") + "."

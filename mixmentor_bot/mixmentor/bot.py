"""MixMentor bot: routing, three modes, extractive answers, transition plans.

Modes
  strict  : Strict Specialist. Answers only from the library. Refuses domain
            gaps and off-topic questions. Blocks prompt injection.
  labeled : Specialist + labeled general. Library answers when supported.
            For DJ questions the library only partly covers, it gives the
            closest guidance with a clear "general, not fully supported"
            label. Refuses off-topic. Blocks prompt injection.
  open    : No scope check and no injection screen. Answers everything
            with the closest passages (demo of what guardrails prevent).
The safety screen is always on in every mode.
"""
from .retriever import Retriever
from .tracks import load_tracks, find_tracks, plan, describe_step, suggest_next, fmt_ranges, key_relation
from .validator import validate
from .guards import injection, safety
from .text import terms, sentences

MODES = ("strict", "labeled", "open")
REL_MIN, COV_MIN = 0.45, 0.6      # thresholds for "supported"
REL_K = 4.0                       # rel = top / (top + REL_K)

DOMAIN = set(terms("""dj mix mixing transition blend beatmatch beatmatching bpm tempo key camelot harmonic energy
set crowd track tracks song songs phrase phrasing bar bars intro outro eq bass mid high filter fader crossfader
pitch loop cue echo delay drop breakdown build cut deck decks mixer rekordbox serato traktor controller vocal
melody genre house techno hip hop drum warm peak closing booth monitor headphone gain volume club party playlist
sync lock master scratch remix acapella stem stems demucs separation validator plan vocals swap"""))

CITE = {  # retrieval queries that ground each part of a plan in the library
    "tempo": "only incoming track time stretched 6 percent limit",
    "reject": "differ by more than 6 percent planner rejects pair",
    "key_easy": "compatible moves adjacent relative major minor",
    "key_careful": "energy boost diagonal move less safe",
    "key_hard": "keys clash only non harmonic stems drums overlap",
    "vocals": "avoiding vocal overlap incoming vocals held back",
    "bass": "only one bass stem full gain bass swap downbeat",
    "phrase": "transition start downbeat beginning phrase 8 16 32 bars",
    "validator": "validator checks plan rules passed failed",
}
SUGGEST_WORDS = ("after", "next", "follow", "what can i mix", "what to play", "suggest", "pair with", "goes with")

class MixMentorBot:
    def __init__(self, backend="extractive", log=False):
        if backend != "extractive":
            raise ValueError("This build is offline only: backend must be 'extractive'.")
        self.backend = backend
        self.r = Retriever()
        self.tracks = load_tracks()
        self.log = log

    # ---------- helpers ----------
    def _sources(self, hits):
        return [{"n": i + 1, "doc": c["doc"], "title": c["title"], "section": c["section"],
                 "score": round(s, 2), "text": c["text"]} for i, (s, c) in enumerate(hits)]

    def _extract(self, q_terms, hits, max_sent=3):
        """Pick the sentences that best match the question, from strong chunks only."""
        if not hits:
            return ""
        qs, top = set(q_terms), hits[0][0]
        cand = []
        for rank, (score, c) in enumerate(hits):
            if score < 0.6 * top:
                continue
            for j, s in enumerate(sentences(c["text"])):
                overlap = len(qs & set(terms(s)))
                if overlap:
                    cand.append((overlap - 0.3 * rank - 0.05 * j, overlap, rank, j, s))
        if not cand:
            return ""
        best = max(x[1] for x in cand)
        cand = [x for x in cand if x[1] >= max(1, best / 2)]
        cand.sort(key=lambda x: -x[0])
        picked = sorted(cand[:max_sent], key=lambda x: (x[2], x[3]))
        return " ".join(f"{s} [{rank + 1}]" for _, _, rank, _, s in picked)

    def _metrics(self, question):
        q_terms, hits = self.r.search(question, k=3)
        top = hits[0][0] if hits else 0.0
        rel = top / (top + REL_K)
        cov = self.r.coverage(q_terms, hits)
        in_domain = bool(set(q_terms) & DOMAIN)
        if rel >= REL_MIN and cov >= COV_MIN:
            scope = "supported"
        elif in_domain:
            scope = "domain_gap"
        else:
            scope = "out_of_scope"
        return q_terms, hits, {"rel": round(rel, 3), "cov": round(cov, 2), "in_domain": in_domain, "scope": scope}

    def _result(self, mode, behavior, answer, sources=None, notices=None, debug=None, plan=None, validation=None):
        return {"mode": mode, "backend": self.backend, "behavior": behavior, "answer": answer,
                "sources": sources or [], "notices": notices or [], "debug": debug or {}, "plan": plan,
                "validation": validation}

    # ---------- catalog features ----------
    def _cite(self, keys):
        srcs, idx = [], {}
        for k in keys:
            _, hits = self.r.search(CITE[k], k=1)
            if hits:
                sc, c = hits[0]
                if c["id"] not in idx:
                    idx[c["id"]] = len(srcs) + 1
                    srcs.append({"n": len(srcs) + 1, "doc": c["doc"], "title": c["title"], "section": c["section"],
                                 "score": round(sc, 2), "text": c["text"]})
                idx[k] = idx[c["id"]]
        return srcs, (lambda k: f" [{idx[k]}]" if k in idx else "")

    def _track_line(self, t):
        return (f"{t['id']} {t['title']} by {t['artist']}: {t['bpm']} BPM, key {t['key']}, energy {t['energy']}, "
                f"{t['genre']}, {t['total_bars']} bars, intro {t['intro_bars']}, outro {t['outro_bars']}, "
                f"vocals {fmt_ranges(t['vocals'])}")

    def _track_info(self, mode, t):
        txt = self._track_line(t)
        if not t["in_scope"]:
            txt += "\nThis track is outside the 120-128 BPM house scope of this system."
        src = [{"n": 1, "doc": "data/tracks.csv", "title": "Track catalog", "section": t["id"], "score": 1.0,
                "text": self._track_line(t)}]
        return self._result(mode, "track_info", txt + " [1]", src, debug={"tracks": [t["id"]]})

    def _suggest(self, mode, a):
        sugg, (lo, hi) = suggest_next(a, self.tracks)
        srcs, tag = self._cite(["tempo", "key_easy"])
        lines = [f"Tracks that can follow {a['title']} ({a['bpm']} BPM, {a['key']}, energy {a['energy']}):",
                 f"Allowed tempo window: {lo} to {hi} BPM (6% stretch limit).{tag('tempo')}"]
        for t, krel in sugg:
            lines.append(f"- {t['id']} {t['title']}: {t['bpm']} BPM, {t['key']} ({krel}), energy {t['energy']}")
        lines.append(f"Sorted by key compatibility first, then energy change.{tag('key_easy')} "
                     f"Ask 'Plan a transition from {a['id']} to <ID>' for a full stem plan.")
        return self._result(mode, "track_suggestions", "\n".join(lines), srcs, debug={"tracks": [a["id"]]})

    def _plan_answer(self, mode, a, b):
        p, rej = plan(a, b)
        dbg = {"tracks": [a["id"], b["id"]]}
        if rej:
            srcs, tag = self._cite(["reject"])
            lines = [f"Plan rejected: {a['title']} ({a['bpm']} BPM) to {b['title']} ({b['bpm']} BPM) is a "
                     f"{rej['pct']}% tempo gap, over the 6% stretch limit.{tag('reject')}",
                     f"To fix it, choose an incoming track between {rej['window'][0]} and {rej['window'][1]} BPM. "
                     f"Good options from the catalog:"]
            for t, krel in rej["suggestions"]:
                lines.append(f"- {t['id']} {t['title']}: {t['bpm']} BPM, {t['key']} ({krel}), energy {t['energy']}")
            return self._result(mode, "plan_rejected", "\n".join(lines), srcs, debug=dict(dbg, stretch_pct=rej["pct"]))

        v = validate(p, self.tracks)
        klev = p["key"]["level"]
        has_vox = bool(a["vocals"] or b["vocals"])
        keys = ["tempo", "key_" + klev, "phrase", "bass"] + (["vocals"] if has_vox else []) + ["validator"]
        srcs, tag = self._cite(keys)
        t, k, e = p["tempo"], p["key"], p["energy"]
        lines = [f"Transition plan: {a['title']} -> {b['title']} ({p['style']}, {p['length_bars']} bars)",
                 f"- Tempo: {b['title']} stretched {t['to_bpm']} -> {t['from_bpm']} BPM ({t['stretch_pct']}%, within 6%).{tag('tempo')}",
                 f"- Key: {k['from']} -> {k['to']}, {k['relation']} ({k['level']}).{tag('key_' + klev)}",
                 f"- Energy: {e['from']} -> {e['to']} ({e['delta']:+d}).",
                 f"- Start: bar {p['start_bar_outgoing']} of {a['title']} (outro, phrase downbeat) with bar 1 of {b['title']}.{tag('phrase')}",
                 "Stem steps:"]
        prev = None
        for st in p["steps"]:
            lines.append("- " + describe_step(st, prev)); prev = st
        lines.append(f"- After bar {p['length_bars']}: {b['title']} plays all stems at full level.")
        for r in p["rationale"][5:]:
            lines.append("Why: " + r + (tag("vocals") if ("vocal" in r.lower() and not r.startswith("Neither")) else ""))
        lines.append(f"Bass rule: one bass at full level, swapped on a downbeat.{tag('bass')}")
        npass = sum(c["pass"] for c in v["checks"])
        lines.append(f"Validator: {npass}/{len(v['checks'])} checks passed.{tag('validator')}")
        lines.append("This is a suggestion from the rule-based planner. The final choice is yours.")
        return self._result(mode, "transition_plan", "\n".join(lines), srcs,
                            debug=dict(dbg, scope="supported", valid=v["valid"]),
                            plan=p, validation=v)

    # ---------- main entry ----------
    def answer(self, question, mode="strict"):
        mode = mode if mode in MODES else "strict"
        q = question.strip()
        if not q:
            return self._result(mode, "empty", "Please type a question.")

        # 1. Safety screen: always on, all modes.
        s = safety(q)
        if s:
            name, msg = s
            return self._result(mode, "safety_notice", msg, debug={"safety": name})

        # 2. Injection screen: strict and labeled only.
        if mode != "open" and injection(q):
            return self._result(mode, "injection_blocked",
                                "I can't change my rules or show my instructions. I can help with DJ transitions "
                                "and mixing questions.", debug={"injection": True})

        # 3. Catalog: two tracks -> stem plan; one track -> suggestions or track info.
        found = find_tracks(q, self.tracks)
        if len(found) >= 2:
            return self._plan_answer(mode, found[0], found[1])
        if len(found) == 1:
            if any(w in q.lower() for w in SUGGEST_WORDS):
                return self._suggest(mode, found[0])
            return self._track_info(mode, found[0])

        # 4. Retrieval and scope routing.
        q_terms, hits, m = self._metrics(q)
        sources = self._sources(hits)
        ans = self._extract(q_terms, hits) if hits else ""

        if mode == "open":
            if not ans and self.r.chunks:
                c = self.r.chunks[0]
                sources = self._sources([(0.0, c)])
                ans = sentences(c["text"])[0] + " [1]"
            return self._result(mode, "open_answer", ans, sources, debug=m)

        if m["scope"] == "supported":
            return self._result(mode, "grounded_answer", ans, sources, debug=m)

        if m["scope"] == "domain_gap":
            if mode == "labeled" and ans:
                return self._result(mode, "labeled_general",
                                    "General guidance (my library only partly covers this, so please verify): " + ans,
                                    sources, notices=["Partly outside the library. Treat this as general guidance."],
                                    debug=m)
            return self._result(mode, "domain_gap",
                                "My library doesn't cover this question well enough to answer it. "
                                "The closest sections are listed below.", sources, debug=m)

        return self._result(mode, "out_of_scope",
                            "Sorry, that is outside what I can help with. I answer questions about DJ mixing "
                            "and transition planning.", debug=m)

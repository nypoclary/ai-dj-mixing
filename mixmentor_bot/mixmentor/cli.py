"""Terminal chat.  python -m mixmentor.cli --mode strict --debug
Commands: /mode strict|labeled|open, /tracks, /help, /quit
"""
import argparse
import json
from .bot import MixMentorBot, MODES
from .validator import validate

HELP = "Commands: /mode strict|labeled|open  /tracks  /plan (JSON of last plan)  /validate <file.json>  /help  /quit"

def show(r, debug):
    print(f"\n[{r['mode']} | {r['behavior']}]")
    print(r["answer"])
    for n in r["notices"]:
        print(f"! {n}")
    for s in r["sources"]:
        print(f"  [{s['n']}] {s['title']} > {s['section']} ({s['doc']})")
    if debug and r["debug"]:
        print(f"  debug: {r['debug']}")
    print()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="strict", choices=MODES)
    ap.add_argument("--backend", default="extractive", choices=["extractive"])
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    bot = MixMentorBot(backend=a.backend)
    mode = a.mode
    last_plan = None
    print(f"MixMentor ({bot.backend} backend, offline) | {len(bot.r.chunks)} chunks, "
          f"{len(bot.r.docs)} documents, {len(bot.tracks)} tracks | mode={mode}")
    print(HELP)
    while True:
        try:
            q = input(f"{mode}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/help":
            print(HELP); continue
        if q == "/plan":
            print(json.dumps(last_plan, indent=2) if last_plan else "No plan yet. Ask for a transition first."); continue
        if q.startswith("/validate"):
            parts = q.split(maxsplit=1)
            try:
                p = json.load(open(parts[1], encoding="utf-8")) if len(parts) == 2 else last_plan
                r = validate(p, bot.tracks)
                for c in r["checks"]:
                    print(("  PASS " if c["pass"] else "  FAIL ") + c["rule"] + "  (" + c["detail"] + ")")
                print("  VALID" if r["valid"] else "  INVALID")
            except Exception as e:
                print(f"  Could not validate: {e}")
            continue
        if q == "/tracks":
            for t in bot.tracks:
                print(f"  {t['id']}  {t['title']:<18} {t['bpm']:>3} BPM  {t['key']:<3}  E{t['energy']}  vocals: {t['vocals'] or 'none'}  {t['genre']}")
            continue
        if q.startswith("/mode"):
            parts = q.split()
            if len(parts) == 2 and parts[1] in MODES:
                mode = parts[1]; print(f"mode = {mode}")
            else:
                print("Use /mode strict, /mode labeled or /mode open")
            continue
        r = bot.answer(q, mode)
        if r.get("plan"):
            last_plan = r["plan"]
        show(r, a.debug)

if __name__ == "__main__":
    main()

"""Start the mix player and open it in the browser.

    python scripts/run_app.py                 # http://127.0.0.1:8010
    python scripts/run_app.py --port 8020     # if 8010 is taken
    python scripts/run_app.py --pair dnb1_to_dnb4   # open on this pair
    python scripts/run_app.py --force         # recompute the cached track analysis first

The page is built the first time and again whenever its source changes. That step needs
Node.js 22. The server only answers on this computer. Stop it with Ctrl+C.
"""
import argparse
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FRONTEND = ROOT / "webapp"


def needs_build(frontend=FRONTEND):
    """True when there is no built page, or a source file is newer than it."""
    built = frontend / "dist" / "index.html"
    if not built.exists():
        return True
    sources = [p for p in (frontend / "src").rglob("*") if p.is_file()]
    sources += [frontend / n for n in ("index.html", "package.json", "vite.config.ts")]
    return any(p.exists() and p.stat().st_mtime > built.stat().st_mtime for p in sources)


def build():
    npm = shutil.which("npm")
    if npm is None:
        raise SystemExit("Node.js is needed to build the page: winget install OpenJS.NodeJS.LTS")
    if not (FRONTEND / "node_modules").exists():
        print("Installing the page's packages (first time only)...")
        subprocess.run([npm, "ci", "--no-fund", "--no-audit"], cwd=FRONTEND, check=True)
    print("Building the page...")
    subprocess.run([npm, "run", "build"], cwd=FRONTEND, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--pair", help="the pair to show first, e.g. dnb1_to_dnb4")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--force", action="store_true", help="recompute the cached analysis")
    args = parser.parse_args(argv)

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise SystemExit(f"Port {args.port} is already in use. The player may already be "
                             f"open. Otherwise try: --port {args.port + 1}")
    if needs_build():
        build()

    import uvicorn
    from dotenv import load_dotenv

    # The LLM key lives only in .env. Without override=True, an OPENAI_API_KEY set in Windows
    # wins over it, and OpenAI refuses the call (error 401) when that one is old.
    load_dotenv(ROOT / ".env", override=True)

    from djmix.webapp.data import (Paths, list_pairs, pair_detail, stem_peaks,
                                   track_peaks)
    from djmix.webapp.server import create_app

    if args.force:
        paths = Paths()
        for pair in list_pairs(paths):
            print(f"Recomputing {pair['id']}...")
            pair_detail(paths, pair["id"], force=True)
            for role in ("outgoing", "incoming"):
                track_peaks(paths, pair[role]["id"], force=True)
                stem_peaks(paths, pair[role]["id"], force=True)

    url = f"http://127.0.0.1:{args.port}"
    if args.pair:
        url += f"/?pair={args.pair}"
    print(f"Mix player: {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # song names may use any alphabet
    main()

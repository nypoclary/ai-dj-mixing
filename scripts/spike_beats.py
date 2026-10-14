"""Spike: beat tracking on one track. Prints beat statistics and writes a click overlay.

Input must be a converted WAV: run scripts/convert_to_wav.py first.

Usage (from the project root, with the venv active):
    python scripts/spike_beats.py data/tracks_wav/my_track.wav
    python scripts/spike_beats.py data/tracks_wav/my_track.wav --force            # ignore the cache
    python scripts/spike_beats.py data/tracks_wav/my_track.wav --backend librosa  # try the fallback
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# Make the djmix package in src/ importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config  # noqa: E402
from djmix.analyze.beats import cache_path, get_beats  # noqa: E402
from djmix.clicks import write_click_overlay  # noqa: E402


def find_bpm_guess(audio_path):
    """Return bpm_guess from data/tracks.csv for this track (matched by file name without extension), or None."""
    if not config.TRACKS_CSV.exists():
        return None
    with open(config.TRACKS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if Path(row["filename"]).stem == Path(audio_path).stem and row["bpm_guess"]:
                return float(row["bpm_guess"])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio_path")
    parser.add_argument("--backend", choices=["beat_this", "librosa"], default=None)
    parser.add_argument("--force", action="store_true", help="recompute even if cached")
    args = parser.parse_args()

    backend = args.backend or config.BEAT_BACKEND
    was_cached = cache_path(args.audio_path, backend=backend).exists() and not args.force

    start = time.time()
    beats, downbeats = get_beats(args.audio_path, backend=backend, force=args.force)
    seconds = time.time() - start

    duration = sf.info(args.audio_path).duration
    interval = np.median(np.diff(beats))
    bpm = 60 / interval

    print(f"backend: {backend}")
    print(f"time: {seconds:.1f} s for {duration:.1f} s of audio" + ("  (from cache; use --force to re-run)" if was_cached else ""))
    print(f"beats: {len(beats)} | downbeats: {len(downbeats)}")
    print(f"first 8 beats (s): {np.round(beats[:8], 3).tolist()}")
    print(f"first 4 downbeats (s): {np.round(downbeats[:4], 3).tolist()}")
    print(f"last beat {beats[-1]:.2f} s vs duration {duration:.2f} s -> looks like seconds: {beats[-1] <= duration}")
    print(f"median beat interval {interval:.4f} s -> {bpm:.2f} BPM")

    bpm_guess = find_bpm_guess(args.audio_path)
    if bpm_guess:
        diff = 100 * (bpm - bpm_guess) / bpm_guess
        print(f"bpm_guess in tracks.csv: {bpm_guess:.2f} -> difference {diff:+.1f}%")
    else:
        print("bpm_guess: not found in data/tracks.csv for this file name")

    config.CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.CHECKS_DIR / f"{Path(args.audio_path).stem}_{backend}_clicks.wav"
    write_click_overlay(args.audio_path, beats, downbeats, out_path)
    print(f"click overlay: {out_path}")


if __name__ == "__main__":
    main()

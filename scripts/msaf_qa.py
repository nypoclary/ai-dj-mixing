"""msaf QA: do msaf's section boundaries line up with 16-bar phrases?

For each track in data/tracks.csv (converted WAV):
  1. Run msaf with the "sf" and "foote" boundary algorithms.
  2. Build a bar grid from Beat This: start at the first downbeat, bar length = 4 beats
     at the beat tempo (house is constant tempo).
  3. Count the boundaries that fall within +-1 bar of a multiple of 16 bars.
  4. Compare with chance: a random time is within +-1 bar of a 16-bar line 3 times in 16
     (18.75%). Fixed 16-bar blocks sit on the grid by definition, so msaf only adds
     something if its boundaries are clearly above chance (it then tells us WHICH
     16-bar lines are real section changes).

Writes outputs/qa/msaf_qa.csv.

Usage (from the project root, with the venv active):
    python scripts/msaf_qa.py
"""
import csv
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config  # noqa: E402
from djmix.analyze.beats import get_beats, qa_beats  # noqa: E402

ALGORITHMS = ["sf", "foote"]
PHRASE_BARS = 16
TOLERANCE_BARS = 1
CHANCE = (2 * TOLERANCE_BARS + 1) / PHRASE_BARS  # 3/16 = 0.1875
CSV_COLUMNS = [
    "track_id", "algorithm", "status", "n_boundaries", "n_on_16bar_grid", "fraction_on_grid",
    "chance_fraction", "n_fixed_16bar_blocks", "bar_seconds", "first_downbeat_s", "runtime_s",
    "boundaries_s",
]


def run_msaf(wav_path, algorithm):
    """Return msaf boundary times (s).

    msaf writes files next to its input: a features file in the current folder, and an
    "estimations" folder one level above the audio (it assumes a dataset layout). So msaf
    runs on a copy of the WAV inside a temporary folder; everything it writes is removed
    with that folder and nothing lands in data/.
    """
    import msaf

    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        audio_dir = Path(folder) / "audio"
        audio_dir.mkdir()
        wav_copy = audio_dir / Path(wav_path).name
        shutil.copyfile(wav_path, wav_copy)
        os.chdir(folder)
        try:
            boundaries, _labels = msaf.process(str(wav_copy), boundaries_id=algorithm, labels_id="fmc2d")
        finally:
            os.chdir(old_cwd)
    return np.asarray(boundaries, dtype=float)


def grid_position(times, first_downbeat, bar_seconds):
    """Return, for each time, its distance (in bars) to the nearest multiple of 16 bars."""
    bars = (np.asarray(times) - first_downbeat) / bar_seconds
    return np.abs(bars - PHRASE_BARS * np.round(bars / PHRASE_BARS))


def main():
    config.QA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TRACKS_CSV, newline="", encoding="utf-8") as f:
        tracks = list(csv.DictReader(f))

    rows = []
    for track in tracks:
        track_id = track["track_id"]
        wav_path = config.TRACKS_WAV_DIR / (Path(track["filename"]).stem + ".wav")
        duration = sf.info(wav_path).duration

        # Bar grid from Beat This (cached from scripts/beat_qa.py).
        beats, downbeats = get_beats(wav_path, track_id=track_id, backend="beat_this")
        bpm = qa_beats(beats, downbeats)["bpm_from_beats"]
        bar_seconds = 4 * 60.0 / bpm
        first_downbeat = downbeats[0]
        n_fixed_blocks = int((duration - first_downbeat) // (PHRASE_BARS * bar_seconds))

        for algorithm in ALGORITHMS:
            row = {"track_id": track_id, "algorithm": algorithm, "chance_fraction": round(CHANCE, 4),
                   "n_fixed_16bar_blocks": n_fixed_blocks, "bar_seconds": round(bar_seconds, 4),
                   "first_downbeat_s": round(first_downbeat, 2)}
            start = time.time()
            try:
                boundaries = run_msaf(wav_path, algorithm)
            except Exception as error:
                row.update(status=f"CRASH: {type(error).__name__}: {error}"[:200], runtime_s=round(time.time() - start, 1))
                rows.append(row)
                print(f"{track_id} {algorithm}: {row['status']}")
                continue

            # Ignore the track start and end, which msaf always reports.
            inner = boundaries[(boundaries > 1.0) & (boundaries < duration - 1.0)]
            on_grid = grid_position(inner, first_downbeat, bar_seconds) <= TOLERANCE_BARS
            fraction = float(on_grid.mean()) if len(inner) else 0.0
            row.update(status="ok", n_boundaries=len(inner), n_on_16bar_grid=int(on_grid.sum()),
                       fraction_on_grid=round(fraction, 3), runtime_s=round(time.time() - start, 1),
                       boundaries_s=" ".join(f"{t:.1f}" for t in inner))
            rows.append(row)
            print(f"{track_id} {algorithm:5s}: {len(inner):2d} boundaries, {int(on_grid.sum()):2d} on 16-bar grid "
                  f"({100 * fraction:.0f}% vs chance {100 * CHANCE:.0f}%), {row['runtime_s']} s")

    with open(config.QA_DIR / "msaf_qa.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {config.QA_DIR / 'msaf_qa.csv'}")


if __name__ == "__main__":
    main()

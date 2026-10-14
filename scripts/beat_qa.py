"""Beat tracking QA on the tracks in data/tracks.csv (automatic checks only).

For each track (converted WAV in data/tracks_wav/):
  1. Run get_beats() with Beat This (final0) and with librosa.
  2. Run qa_beats() on each result and write outputs/qa/beat_qa.csv.
  3. If Beat This final0 gets REVIEW, also run final1 and final2 on that track.
  4. Write a click overlay per track/backend/model to outputs/checks/.
  5. Write outputs/qa/listen_timestamps.txt: first downbeat, middle of the breakdown,
     and the outro, for listening checks.

Usage (from the project root, with the venv active):
    python scripts/convert_to_wav.py   # first, if not done yet
    python scripts/beat_qa.py           # uses cached beats where available
    python scripts/beat_qa.py --force   # recompute beats (needed for real inference times)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config  # noqa: E402
from djmix.analyze.beats import cache_path, get_beats, model_name, qa_beats  # noqa: E402
from djmix.clicks import write_click_overlay  # noqa: E402

CSV_COLUMNS = [
    "track_id", "backend", "model", "bpm_guess", "bpm_from_beats", "bpm_from_bars",
    "bpm_vs_guess_pct", "fraction_4beat_bars", "downbeat_interval_cv", "half_double_flag",
    "verdict", "inference_seconds",
]
EXTRA_MODELS = ["final1", "final2"]  # tried only when final0 gets REVIEW
LOW_ENERGY_RATIO = 0.5  # a bar is "low energy" below this fraction of the median bar energy


def read_tracks():
    """Return the rows of data/tracks.csv as dicts."""
    with open(config.TRACKS_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_one(wav_path, track_id, backend, model, bpm_guess, force):
    """Run beat tracking + QA once. Returns (csv_row, qa_dict, beats, downbeats)."""
    model = model_name(backend, model)
    was_cached = cache_path(wav_path, track_id, backend, model).exists() and not force

    start = time.time()
    beats, downbeats = get_beats(wav_path, track_id=track_id, backend=backend, model=model, force=force)
    seconds = time.time() - start

    qa = qa_beats(beats, downbeats, bpm_guess=bpm_guess)
    verdict = qa["verdict"] if not qa["reasons"] else "REVIEW: " + "; ".join(qa["reasons"])
    row = {
        "track_id": track_id,
        "backend": backend,
        "model": model,
        "bpm_guess": bpm_guess,
        "bpm_from_beats": round(qa["bpm_from_beats"], 2),
        "bpm_from_bars": round(qa["bpm_from_bars"], 2),
        "bpm_vs_guess_pct": None if qa["bpm_vs_guess_pct"] is None else round(qa["bpm_vs_guess_pct"], 2),
        "fraction_4beat_bars": round(qa["fraction_4beat_bars"], 3),
        "downbeat_interval_cv": round(qa["downbeat_interval_cv"], 4),
        "half_double_flag": qa["half_double_flag"],
        "verdict": verdict,
        "inference_seconds": "cached" if was_cached else round(seconds, 1),
    }
    return row, qa, beats, downbeats


def bar_low_energy(wav_path, downbeats, max_freq=150.0):
    """Return the mean kick/bass energy (below max_freq Hz) of each bar between downbeats."""
    y, sr = librosa.load(wav_path, sr=22050, mono=True)
    hop = 512
    spectrum = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low = spectrum[freqs <= max_freq].sum(axis=0)
    frames = librosa.time_to_frames(downbeats, sr=sr, hop_length=hop)
    return np.array([low[a:b].mean() if b > a else 0.0 for a, b in zip(frames[:-1], frames[1:])])


def longest_low_energy_run(downbeats, energy):
    """Return (start_s, end_s, n_bars) of the longest run of bars below LOW_ENERGY_RATIO * median."""
    is_low = energy < LOW_ENERGY_RATIO * np.median(energy)
    best_start, best_len, run_start = 0, 0, None
    for i, low in enumerate(list(is_low) + [False]):  # the extra False closes a final run
        if low and run_start is None:
            run_start = i
        elif not low and run_start is not None:
            if i - run_start > best_len:
                best_start, best_len = run_start, i - run_start
            run_start = None
    if best_len == 0:
        return None
    return downbeats[best_start], downbeats[best_start + best_len], best_len


def mmss(seconds):
    """Format seconds as m:ss.s"""
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute beats even if cached")
    args = parser.parse_args()

    config.QA_DIR.mkdir(parents=True, exist_ok=True)
    config.CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    rows, details, listen_lines = [], {}, []

    for track in read_tracks():
        track_id = track["track_id"]
        wav_path = config.TRACKS_WAV_DIR / (Path(track["filename"]).stem + ".wav")
        if not wav_path.exists():
            print(f"{track_id}: {wav_path} missing. Run scripts/convert_to_wav.py first.")
            continue
        bpm_guess = float(track["bpm_guess"]) if track["bpm_guess"] else None

        runs = [("beat_this", config.BEAT_THIS_CHECKPOINT), ("librosa", None)]
        results = {}
        i = 0
        while i < len(runs):
            backend, model = runs[i]
            row, qa, beats, downbeats = run_one(wav_path, track_id, backend, model, bpm_guess, args.force)
            print(f"{track_id} {backend:9s} {row['model']:10s} {row['bpm_from_beats']:7.2f} BPM  {row['verdict']}")
            rows.append(row)
            details[f"{track_id}/{backend}/{row['model']}"] = qa
            results[(backend, row["model"])] = (beats, downbeats)

            click_path = config.CHECKS_DIR / f"{track_id}_{backend}_{row['model']}_clicks.wav"
            write_click_overlay(wav_path, beats, downbeats, click_path)

            # B3: if the default Beat This model needs review, also try the other models.
            if backend == "beat_this" and model == config.BEAT_THIS_CHECKPOINT and qa["verdict"] == "REVIEW":
                runs[i + 1:i + 1] = [("beat_this", m) for m in EXTRA_MODELS]
            i += 1

        # Listening timestamps, from the default Beat This result.
        beats, downbeats = results[("beat_this", config.BEAT_THIS_CHECKPOINT)]
        duration = sf.info(wav_path).duration
        breakdown = longest_low_energy_run(downbeats, bar_low_energy(wav_path, downbeats))
        listen_lines.append(f"{track_id}  {track['artist']} - {track['title']}  ({wav_path.name}, {mmss(duration)})")
        listen_lines.append(f"  1. first downbeat:  {mmss(downbeats[0])}")
        if breakdown:
            start, end, n_bars = breakdown
            listen_lines.append(f"  2. breakdown:       {mmss((start + end) / 2)}  (middle of {n_bars} low-energy bars, {mmss(start)}-{mmss(end)})")
        else:
            listen_lines.append("  2. breakdown:       none found (no low-energy bars)")
        listen_lines.append(f"  3. outro:           {mmss(max(0.0, duration - 30))} to the end (last 30 s)")
        listen_lines.append("")

    with open(config.QA_DIR / "beat_qa.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (config.QA_DIR / "beat_qa_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    header = ("Listening checks. Click files: outputs/checks/<track_id>_<backend>_<model>_clicks.wav\n"
              "Loud high click = downbeat, quiet low click = other beat.\n\n")
    (config.QA_DIR / "listen_timestamps.txt").write_text(header + "\n".join(listen_lines), encoding="utf-8")
    print(f"\nWrote {config.QA_DIR / 'beat_qa.csv'}, beat_qa_details.json, listen_timestamps.txt")


if __name__ == "__main__":
    main()

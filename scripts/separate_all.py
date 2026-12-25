"""Separate the transition regions of every track needed by the v0 pairs into stems.

Only the regions that the pairs actually need are separated, not whole tracks
(see CLAUDE.md). Cached regions are skipped unless --force is given.

    python scripts/separate_all.py --dry-run     # show the plan and the time estimate
    python scripts/separate_all.py               # run it
    python scripts/separate_all.py --tracks t01  # just one track
    python scripts/separate_all.py --force       # re-separate even if cached
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config
from djmix.audio_io import wav_info
from djmix.separate import get_stems, needed_regions, roles_from_pairs

# Measured on this machine: htdemucs runs at about 1.05x real time on the CPU.
SECONDS_PER_AUDIO_SECOND = 1.05


def read_tracks_csv():
    """Return {track_id: row dict} from data/tracks.csv."""
    with config.TRACKS_CSV.open(encoding="utf-8", newline="") as f:
        return {row["track_id"]: row for row in csv.DictReader(f)}


def wav_path_for(row):
    """Return the converted WAV for a tracks.csv row.

    tracks.csv names the ORIGINAL file (Song1.mp3); the pipeline reads the converted
    WAV of the same name (Song1.wav) from data/tracks_wav/.
    """
    return config.TRACKS_WAV_DIR / (Path(row["filename"]).stem + ".wav")


def build_jobs(track_ids=None):
    """Work out every (track, region) that needs separating. Returns a list of job dicts.

    Each job records the track, the WAV, the region name and its start/end in seconds.
    """
    tracks = read_tracks_csv()
    roles = roles_from_pairs(config.V0_PAIRS)
    wanted = sorted(roles) if track_ids is None else list(track_ids)

    jobs = []
    for track_id in wanted:
        if track_id not in tracks:
            raise SystemExit(f"Track {track_id} is not in {config.TRACKS_CSV}.")
        if track_id not in roles:
            raise SystemExit(
                f"Track {track_id} is not used by any v0 pair ({config.V0_PAIRS}), "
                "so no region is needed."
            )
        wav = wav_path_for(tracks[track_id])
        if not wav.exists():
            raise SystemExit(
                f"{wav} is missing. Convert the tracks first: python scripts/convert_to_wav.py"
            )
        duration, _, _ = wav_info(wav)
        for name, start_s, end_s in needed_regions(duration, roles[track_id]):
            jobs.append({
                "track_id": track_id,
                "wav": wav,
                "duration": duration,
                "region_name": name,
                "start_s": start_s,
                "end_s": end_s,
                "roles": sorted(roles[track_id]),
            })
    return jobs


def print_plan(jobs):
    """Print the region table and the estimated run time."""
    print(f"\n{'TRACK':<7} {'ROLES':<22} {'REGION':<7} {'SPAN (s)':<18} {'AUDIO':>8}")
    print("-" * 70)
    total = 0.0
    for job in jobs:
        span = f"{job['start_s']:.1f} - {job['end_s']:.1f}"
        seconds = job["end_s"] - job["start_s"]
        total += seconds
        print(f"{job['track_id']:<7} {','.join(job['roles']):<22} {job['region_name']:<7} "
              f"{span:<18} {seconds:>7.1f}s")
    print("-" * 70)
    minutes = total * SECONDS_PER_AUDIO_SECOND / 60
    print(f"{len(jobs)} region(s), {total:.1f}s of audio, "
          f"estimated ~{minutes:.0f} min at {SECONDS_PER_AUDIO_SECOND}x real time.")
    print(f"Stems are cached in {config.STEMS_DIR}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", nargs="+", metavar="ID",
                        help="track ids to separate (default: every track in config.V0_PAIRS)")
    parser.add_argument("--force", action="store_true",
                        help="re-separate even if cached stems exist")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the time estimate, then stop")
    args = parser.parse_args()

    jobs = build_jobs(args.tracks)
    print_plan(jobs)
    if args.dry_run:
        print("Dry run: nothing was separated.")
        return

    started = time.time()
    for number, job in enumerate(jobs, start=1):
        label = f"[{number}/{len(jobs)}] {job['track_id']} {job['region_name']}"
        seconds = job["end_s"] - job["start_s"]
        print(f"{label}: {seconds:.1f}s of audio ...", flush=True)
        record = get_stems(
            job["wav"],
            track_id=job["track_id"],
            region_name=job["region_name"],
            start_s=job["start_s"],
            end_s=job["end_s"],
            force=args.force,
        )
        folder = Path(record["stems"]["drums"]).parent
        if record["from_cache"]:
            print(f"{label}: already cached, skipped -> {folder}", flush=True)
        else:
            print(f"{label}: done in {record['elapsed_seconds']:.0f}s -> {folder}", flush=True)

    total = time.time() - started
    print(f"\nAll {len(jobs)} region(s) ready in {total / 60:.1f} min.")
    print(f"Stems: {config.STEMS_DIR}")


if __name__ == "__main__":
    main()

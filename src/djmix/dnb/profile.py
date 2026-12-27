"""Load the drum and bass settings from rules_dnb.yaml."""
import csv

import yaml

from djmix import config

PROFILE_FILE = config.ROOT / "rules_dnb.yaml"
TRACKS_CSV = config.ROOT / "data" / "dnb_tracks.csv"


def load_profile(path=None):
    """Return the whole profile as a dict: rules, style, excerpt, grid_repair, ..."""
    path = PROFILE_FILE if path is None else path
    return yaml.safe_load(path.read_text(encoding="utf-8"))


PROFILE = load_profile()
RULES = PROFILE["rules"]


def read_tracks(path=None):
    """Return {track_id: {"wav", "title", "beat1_shift", "phrase_start_s"}}, from
    data/dnb_tracks.csv.

    beat1_shift is the MANUAL correction: 0 keeps the automatic beat 1, and 1, 2 or 3
    move it that many beats later. Edit the CSV and re-run to apply it.
    phrase_start_s is optional: the time in seconds where a 16-bar phrase starts, marked by
    hand when the automatic answer is wrong.
    """
    path = TRACKS_CSV if path is None else path
    tracks = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            shift = int(row["beat1_shift"] or 0)
            if shift not in (0, 1, 2, 3):
                raise ValueError(f"{row['track_id']}: beat1_shift must be 0, 1, 2 or 3, "
                                 f"got {shift}.")
            tracks[row["track_id"]] = {
                "wav": config.TRACKS_WAV_DIR / row["wav"],
                "title": f"{row['artist']} - {row['title']}",
                "beat1_shift": shift,
                "phrase_start_s": float(row["phrase_start_s"])
                if row.get("phrase_start_s") else None,
            }
    return tracks

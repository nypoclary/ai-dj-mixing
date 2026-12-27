"""Mix two drum and bass songs with one command, then open the player.

    python scripts/mix_two.py "data/tracks/Song A.mp3" "data/tracks/Song B.mp3"
    python scripts/mix_two.py dnb1 dnb4            # songs that are already in the list
    python scripts/mix_two.py A.mp3 B.mp3 --yes    # do not stop to ask about the clicks

The first song plays out and the second one comes in. The steps are:
  1. convert   each song to WAV (the originals are only read)
  2. register  new songs in data/dnb_tracks.csv
  3. analyze   the beats, stems, phrases and drops
  4. listen    you hear each new song with clicks, and can correct where a phrase starts
  5. mix       the baseline and the naive version
  6. open      the player on this pair

Every step is skipped when its result already exists, and no mix is ever overwritten.
No LLM is called. The LLM version is a separate, paid step (scripts/plan_dnb_llm.py).
"""
import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_dnb_mix
import render_dnb_naive
import run_app
from convert_to_wav import AUDIO_EXTENSIONS, convert_file
from djmix import config
from djmix.analyze.beats import get_beats
from djmix.audio_io import wav_info
from djmix.clicks import write_click_overlay
from djmix.dnb.analyze import drops_on_any_bar, steady_grid
from djmix.dnb.grid_repair import GridRejected
from djmix.dnb.profile import RULES, read_tracks
from djmix.plan import load_plan
from djmix.webapp.data import Paths, track_analysis

UNKNOWN_ARTIST = "Unknown artist"


class Stop(Exception):
    """This cannot go on. The message explains why in plain words."""


class NoPlan(Stop):
    """The baseline cannot mix this pair in this order."""

    def __init__(self, a, b, reason, other_error):
        self.reason = f"The baseline cannot mix {a} into {b}. {reason}"
        self.other_works = other_error is None
        other = (f"The other order works: python scripts/mix_two.py {b} {a}"
                 if self.other_works else
                 f"The other order does not work either: {other_error}")
        super().__init__(f"{self.reason}\n  {other}")


# ---------------------------------------------------------------- 1. convert

def source_duration(path):
    """Length in seconds of any audio file, read with ffprobe."""
    answer = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                             "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(answer.stdout)
    except ValueError:
        raise Stop(f"{path.name} could not be read as audio.") from None


def to_wav(path):
    """Return the converted WAV of a song, converting it first if needed."""
    if not path.is_file():
        raise Stop(f"{path} is not a file, and not the ID of a song in the list.")
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise Stop(f"{path.name} is not an audio file this program can read "
                   f"({', '.join(sorted(AUDIO_EXTENSIONS))}).")
    if path.resolve().parent == config.TRACKS_WAV_DIR.resolve():
        return path
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise Stop("ffmpeg is needed to convert songs. See the README.")
    wav = config.TRACKS_WAV_DIR / f"{path.stem}.wav"
    if wav.exists():
        # The same name must also be the same song, or the wrong one would be mixed.
        if abs(source_duration(path) - wav_info(wav)[0]) > 0.5:
            raise Stop(f"Another song called {wav.name} was converted before. Rename one of "
                       f"the two files and try again.")
        return wav
    source_duration(path)  # a clear message if the file is broken
    print(f"Converting {path.name}...")
    wav.parent.mkdir(parents=True, exist_ok=True)
    unfinished = wav.with_name(f"{wav.stem}.part.wav")
    convert_file(path, unfinished)
    unfinished.replace(wav)  # a stopped run never leaves half a song behind
    return wav


# ---------------------------------------------------------------- 2. register

def change_rows(csv_path, change):
    """Apply change(rows) to the song list and save it."""
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, list(reader)
    change(rows)
    temporary = csv_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)


def next_id(tracks):
    numbers = [int(t[3:]) for t in tracks if t.startswith("dnb") and t[3:].isdigit()]
    return f"dnb{max(numbers, default=0) + 1}"


def find_song(name, tracks):
    """Return (track ID or None, WAV) for an ID or a file."""
    if name in tracks:
        if not tracks[name]["wav"].exists():
            raise Stop(f"The audio of {name} is missing: {tracks[name]['wav'].name}")
        return name, tracks[name]["wav"]
    wav = to_wav(Path(name))
    known = [t for t, row in tracks.items() if row["wav"].name.lower() == wav.name.lower()]
    return (known[0] if known else None), wav


def check_steady(name, track_id, wav):
    """Refuse a song without a steady D&B beat, before the slow stem separation."""
    try:
        steady_grid(track_id, wav)
    except GridRejected as error:
        _, downbeats = get_beats(wav, track_id=track_id)
        heard = (f" The beat tracker hears about {240 / np.median(np.diff(downbeats)):.0f} BPM."
                 if len(downbeats) > 1 else "")
        raise Stop(f"{name} cannot be used. This program needs drum and bass with one steady "
                   f"tempo of {RULES['bpm_min']:.0f} to {RULES['bpm_max']:.0f} BPM.{heard}\n"
                   f"  Details: {error}") from None


def register(names, csv_path):
    """Return the two track IDs, adding new songs to the list when both can be used."""
    tracks = read_tracks(csv_path)
    songs = [find_song(name, tracks) for name in names]
    if songs[0][1].resolve() == songs[1][1].resolve():
        raise Stop("Those are the same song. Give two different songs.")
    ids, new = [], []
    for track_id, wav in songs:
        if track_id is None:
            track_id = next_id([*tracks, *ids])
            print(f"Checking the beat of {wav.stem}...")
            check_steady(wav.stem, track_id, wav)
            artist, dash, title = wav.stem.partition(" - ")  # "Artist - Title.mp3"
            if not dash:
                artist, title = UNKNOWN_ARTIST, wav.stem
            new.append({"track_id": track_id, "wav": wav.name, "artist": artist,
                        "title": title, "beat1_shift": "0"})
        ids.append(track_id)
    if new:
        change_rows(csv_path, lambda rows: rows.extend(new))
        for row in new:
            print(f"Added {row['title']} to the list as {row['track_id']}.")
    return ids


# ---------------------------------------------------------------- 3. analyze

def analyze(paths, track_id, tracks):
    row = tracks[track_id]
    try:
        return track_analysis(paths, track_id, row["beat1_shift"], row["phrase_start_s"])
    except GridRejected as error:
        raise Stop(f"{row['title']} cannot be used. {error}") from None


# ---------------------------------------------------------------- 4. listen

def clock(seconds):
    """65.3 -> '1:05.3', the way a music player shows it, plus tenths."""
    tenths = int(round(seconds * 10))
    return f"{tenths // 600}:{tenths % 600 // 10:02d}.{tenths % 10}"


def parse_time(text):
    """'65.3' or '1:05.3' -> 65.3. Raises ValueError for anything else."""
    minutes, _, seconds = text.strip().rpartition(":")
    value = (int(minutes) * 60 if minutes else 0) + float(seconds)
    if not 0 <= value < 36000 or minutes and float(seconds) >= 60:
        raise ValueError(text)
    return value


def write_clicks(analysis, wav, folder):
    """The whole song with a click on every beat, so its times match the song's times."""
    downbeats = np.asarray(analysis["downbeats"])
    beat = (downbeats[1] - downbeats[0]) / 4
    beats = (downbeats[:, None] + beat * np.arange(4)).ravel()
    beats = beats[beats < analysis["duration_s"]]
    phrases = downbeats[analysis["phrase_origin_bar"]::16]
    folder.mkdir(parents=True, exist_ok=True)
    mark = analysis["phrase_start_s"]
    name = "auto" if mark is None else f"phrase_at_{mark:.2f}s"
    return write_click_overlay(wav, beats, downbeats, folder / f"{analysis['track_id']}_{name}.wav",
                               phrases=phrases)


def doubts(analysis):
    """Reasons to listen extra carefully, from what was measured. Empty when there are none."""
    found, usable = [], analysis["grid_report"]["usable_s"]
    if analysis["beat_one"]["confidence"] != "high":
        found.append(f"beat 1 is a guess ({analysis['beat_one']['confidence']} confidence)")
    if analysis["grid_report"]["usable_fraction"] < 1:
        found.append(f"the beat is only steady from {clock(usable[0])} to {clock(usable[1])}")
    if not analysis["drops_bar"]:
        found.append("no drop was found")
    return found


def likely_drops(analysis):
    """Times where full drums and bass start, on ANY bar. Only a hint for the listener."""
    return [analysis["downbeats"][bar] for bar in
            drops_on_any_bar(analysis["bass_active"], analysis["drums_active"])]


def with_phrase_at(paths, track_id, analysis, time_s):
    """Analyze again with a phrase starting on the beat nearest to time_s.

    Returns (analysis, beat1_shift, phrase_start_s). The mark also decides which beat is
    beat 1. The first shift tried should fit; the others are there because marking the song
    can add bars at its start, and then the automatic beat 1 may move.
    """
    first, second = analysis["downbeats"][:2]
    beat = (second - first) / 4
    steps = max(round((time_s - first) / beat), int(np.ceil(-first / beat)))
    mark = round(first + steps * beat, 2)
    for extra in range(4):
        shift = (analysis["manual_shift"] + steps + extra) % 4
        try:
            return track_analysis(paths, track_id, shift, mark), shift, mark
        except GridRejected:
            raise
        except ValueError as error:
            if "is not on beat 1" not in str(error):
                raise
    raise Stop(f"No beat of the song is close enough to {clock(time_s)}.")


def move_phrases(paths, track_id, analysis, time_s):
    """with_phrase_at(), and save the correction in the song list. Returns the analysis."""
    analysis, shift, mark = with_phrase_at(paths, track_id, analysis, time_s)

    def correct(rows):
        for row in rows:
            if row["track_id"] == track_id:
                row["beat1_shift"], row["phrase_start_s"] = str(shift), str(mark)
    change_rows(paths.tracks_csv, correct)
    return analysis


def forget_mark(paths, track_id):
    """Remove a song's mark from the song list and analyze it automatically again."""
    def clear(rows):
        for row in rows:
            if row["track_id"] == track_id:
                row["beat1_shift"], row["phrase_start_s"] = "0", ""
    change_rows(paths.tracks_csv, clear)
    return track_analysis(paths, track_id, 0, None)


def is_used(paths, track_id):
    """True when a saved plan uses this song. Its beat 1 must then stay as it is.

    A FALLBACK file is only the note of a failed LLM run, so it does not count.
    """
    return any(track_id in path.stem.split("_dnb_")[0].split("_to_")
               for folder in (paths.baseline_plans, paths.llm_plans)
               for path in folder.glob("*.json") if "_FALLBACK" not in path.stem)


def play(path):
    """Open a sound file in the computer's own music player, if that is possible."""
    if hasattr(os, "startfile"):
        os.startfile(path)


def confirm_by_ear(paths, track_id, analysis, title, ask=input):
    """Let the user hear the clicks and correct the phrases. Returns the final analysis."""
    wav, first = read_tracks(paths.tracks_csv)[track_id]["wav"], True
    while True:
        clicks = write_clicks(analysis, wav, paths.qa / "clicks")
        drops = [clock(analysis["downbeats"][bar]) for bar in analysis["drops_bar"]]
        print(f"\nListen to {title} ({track_id}):\n  {clicks}")
        if first:
            print("  high click = beat 1, low click = the other beats, "
                  "long beep = a new 16-bar phrase")
        print(f"  Drops found at: {', '.join(drops) or 'none'}. Each one should start with a "
              f"long beep.")
        for reason in doubts(analysis):
            print(f"  WARNING: {reason}.")
        play(clicks)
        while True:
            try:
                answer = ask("Press Enter if it is right. If not, type the time of a drop or "
                             "phrase start, like 1:05.3 (q to stop): ").strip()
            except EOFError:
                raise Stop("Nobody answered. Run it again, or add --yes to skip "
                           "listening.") from None
            if answer.lower() == "q":
                raise Stop("Stopped. The songs are saved in the list, so the next run is "
                           "quicker.")
            if not answer:
                return analysis
            try:
                time_s = parse_time(answer)
            except ValueError:
                print("  That is not a time. Examples: 65.3 or 1:05.3")
                continue
            if time_s >= analysis["duration_s"]:
                print(f"  The song is only {clock(analysis['duration_s'])} long.")
                continue
            break
        print("Moving the phrases...")
        analysis = move_phrases(paths, track_id, analysis, time_s)
        first = False


# ---------------------------------------------------------------- 5. mix

def possible_plan(outgoing, incoming, tracks):
    """Return (plan, warnings), or raise Stop with the reason there is no mix."""
    try:
        plan, errors, warnings = make_dnb_mix.plan_pair(outgoing, incoming, tracks,
                                                        allow_low_end_gap=True)
    except ValueError as error:
        raise Stop(str(error)) from None
    if errors:
        raise Stop("The plan breaks rules: " + " ".join(errors))
    return plan, warnings


def plan_or_explain(outgoing, incoming, tracks):
    """possible_plan(), and when it fails also say whether the other order works."""
    try:
        return possible_plan(outgoing, incoming, tracks)
    except Stop as error:
        a, b = outgoing["track_id"], incoming["track_id"]
        try:
            possible_plan(incoming, outgoing, tracks)
            other_error = None
        except Stop as also:
            other_error = str(also)
        raise NoPlan(a, b, error, other_error) from None


def is_done(plan_path, mix_path, qa_path, plan):
    """True when this mix is finished. Raises Stop rather than touch files that differ."""
    if plan_path.exists() and load_plan(plan_path) != json.loads(json.dumps(plan)):
        raise Stop(f"{plan_path.name} was made with other settings or beats. It and its mix "
                   f"are kept. Move them away first if you want new ones.")
    if mix_path.exists() != qa_path.exists() or mix_path.exists() and not plan_path.exists():
        raise Stop(f"{mix_path.name} is unfinished, because an earlier run was stopped. Nothing "
                   f"is overwritten: move these away and run again:\n  {mix_path}\n  {qa_path}")
    return mix_path.exists()


def make_mixes(paths, analyses, ids, tracks):
    """Make the baseline and the naive mix, unless they exist. Returns the pair's name."""
    pair = f"{ids[0]}_to_{ids[1]}"
    plan, warnings = plan_or_explain(analyses[ids[0]], analyses[ids[1]], tracks)
    files = [f(pair, "baseline") for f in (paths.plan, paths.mix, paths.report)]
    naive = [f(pair, "naive") for f in (paths.plan, paths.mix, paths.report)]
    baseline_done, naive_done = is_done(*files, plan), is_done(*naive, plan)

    print(f"\n{plan['rationale']}")
    for message in plan.get("accepted_rule_breaks", []):
        print(f"RULE BROKEN, mixed anyway and marked in the player: {message}")
    for message in warnings:
        print(f"WARNING: {message}")
    if baseline_done:
        print("The baseline mix already exists.")
    else:
        print("Making the baseline mix...")
        result, alignment = make_dnb_mix.render_and_check(plan, analyses, warnings, *files)
        print(f"  {result['duration_s']:.0f} s. Kick timing: {alignment['verdict']}")
    if naive_done:
        print("The naive mix already exists.")
    else:
        print("Making the naive mix...")
        render_dnb_naive.render_pair(files[0], paths.mixes, paths.qa)
    return pair


# ---------------------------------------------------------------- 6. open

def player_has(port, pair):
    """True when the mix player is running on this port and knows the pair."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/pairs", timeout=5) as answer:
            return any(p["id"] == pair for p in json.load(answer))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def open_player(pair, port=8010):
    """Show the pair in the running player, or start one on the first free port."""
    for number in range(port, port + 10):
        if player_has(number, pair):
            if run_app.needs_build():
                run_app.build()
            url = f"http://127.0.0.1:{number}/?pair={pair}"
            print(f"The player is already running: {url}")
            webbrowser.open(url)
            return
        with socket.socket() as probe:
            free = probe.connect_ex(("127.0.0.1", number)) != 0
        if free:
            run_app.main(["--port", str(number), "--pair", pair])
            return
    raise Stop(f"No free port from {port} to {port + 9}. Close an old player and run "
               f"scripts/run_app.py.")


def main(argv=None, paths=None, ask=input):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outgoing", help="the song that plays first: a file or an ID")
    parser.add_argument("incoming", help="the song that comes in: a file or an ID")
    parser.add_argument("--yes", action="store_true", help="do not stop to check the clicks")
    parser.add_argument("--no-player", action="store_true", help="do not open the player")
    args = parser.parse_args(argv)
    paths = paths or Paths()
    try:
        ids = register([args.outgoing, args.incoming], paths.tracks_csv)
        tracks, analyses = read_tracks(paths.tracks_csv), {}
        for t in ids:  # one at a time: separating stems already uses the whole computer
            print(f"Analyzing {tracks[t]['title']} ({t}). A new song takes a few minutes...")
            analyses[t] = analyze(paths, t, tracks)
        for t in ids:
            if is_used(paths, t):
                continue
            if args.yes:
                for reason in doubts(analyses[t]):
                    print(f"WARNING, not checked by ear: {t}: {reason}.")
            else:
                analyses[t] = confirm_by_ear(paths, t, analyses[t], tracks[t]["title"], ask)
        pair = make_mixes(paths, analyses, ids, read_tracks(paths.tracks_csv))
        if not args.no_player:
            open_player(pair)
    except Stop as error:
        raise SystemExit(f"\n{error}") from None


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # song names may use any alphabet
    sys.stderr.reconfigure(errors="replace")
    main()

"""Mix two dropped songs in the background, one mix at a time.

The steps are the ones in scripts/mix_two.py. Here they run in a thread, and the question
about the clicks is asked on the page instead of in the terminal. The two songs of a job are
only ever mixed with each other.
"""
import hashlib
import re
import shutil
import sys
import threading
import time
import traceback

from djmix import config
from djmix.dnb.profile import read_tracks
from djmix.webapp import llm_job
from djmix.webapp.data import pair_detail, stem_peaks, track_peaks

sys.path.insert(0, str(config.ROOT / "scripts"))
import mix_two  # noqa: E402

MAX_UPLOAD_BYTES = 300 * 1024 * 1024
STEPS = ("Convert the songs and check the beat", "Analyze the first song",
         "Analyze the second song", "Find the drops", "Make the mixes",
         "Prepare the player")
STEPS_WITH_LLM = (*STEPS[:5], "Ask the LLM", "Make the LLM mix", STEPS[5])
NEEDED_GB = 2  # two new songs with their stems and mixes take about 0.8 GB
LLM_STEPS = ("Analyze the songs", "Ask the LLM", "Make the mix", "Prepare the player")
WINDOWS_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"{n}{i}" for n in ("COM", "LPT")
                                               for i in range(1, 10))}


class Busy(Exception):
    """Another mix is being made."""


# ---------------------------------------------------------------- uploads

def clean_name(name):
    """A safe file name from the name the browser sent. Raises ValueError if unusable."""
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "", name)
    stem, dot, ending = name.rpartition(".")
    stem = stem.strip(" .")[:120].strip(" .")
    if f".{ending.lower()}" not in mix_two.AUDIO_EXTENSIONS:
        raise ValueError(f"{name or 'This file'} is not a song file. Use MP3, M4A, WAV, FLAC "
                         f"or OGG.")
    if not stem or stem.split(".")[0].upper() in WINDOWS_NAMES:
        raise ValueError("This file needs a normal name. Rename it and try again.")
    return f"{stem}.{ending.lower()}"


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha1").hexdigest()


async def save_upload(folder, name, chunks):
    """Save one dropped song and return its file name. An existing file is never replaced."""
    name = clean_name(name)
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = folder / f"{time.time_ns()}.part"
    try:
        size = 0
        with unfinished.open("xb") as f:
            async for chunk in chunks:
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise ValueError(f"{name} is too big. The limit is "
                                     f"{MAX_UPLOAD_BYTES // 1024 ** 2} MB.")
                f.write(chunk)
        if size == 0:
            raise ValueError(f"{name} is empty.")
        # The same song again reuses the saved copy. Another song with this name gets a number.
        stem, _, ending = name.rpartition(".")
        number, target = 1, folder / name
        while target.exists():
            if file_hash(target) == file_hash(unfinished):
                return target.name
            number += 1
            target = folder / f"{stem} ({number}).{ending}"
        unfinished.rename(target)
        return target.name
    finally:
        unfinished.unlink(missing_ok=True)  # only this function's own temporary file


# ---------------------------------------------------------------- the job

def baseline_problem(paths, pair):
    """Why this pair has no baseline mix, asked from the baseline planner itself."""
    out_id, in_id, tracks, analyses = llm_job.load_pair(paths, pair)
    if paths.mix(pair, "baseline").exists():
        return None
    try:
        mix_two.possible_plan(analyses[out_id], analyses[in_id], tracks)
    except mix_two.Stop as error:
        reason = str(error)
        for t in (out_id, in_id):
            reason = re.sub(rf"\b{t}\b", lambda _: tracks[t]["title"], reason)
        return (f"The baseline cannot mix this pair. {reason} Naive copies the baseline's mix "
                f"points, so it is missing too.")
    return "The baseline mix of this pair was not made yet."


class Runner:
    """Makes one mix at a time and remembers how far it is."""

    def __init__(self, paths):
        self.paths = paths
        self._lock = threading.Lock()
        self._answered = threading.Event()
        self._answer = None
        self._clicks = None
        self._number = 0  # of the last question
        self._heard = set()  # songs whose beat is settled, by ear or automatically
        self._state = {"status": "idle"}

    def state(self):
        with self._lock:
            state = dict(self._state)
        if state["status"] in ("working", "question"):
            state["step_seconds"] = round(time.time() - state["step_started"])
        state.pop("step_started", None)
        return state

    def _set(self, **changes):
        with self._lock:
            if "step" in changes and changes["step"] != self._state.get("step"):
                changes["step_started"] = time.time()
            self._state = {**self._state, **changes}

    def start(self, outgoing, incoming, check=False, llm_max_usd=0):
        """Start mixing two uploaded files, given by name.

        check: let the user hear the beat of both songs and correct it. Without it the
        automatic choice is used. Songs in a saved mix keep their beat, so that mix stays true.
        llm_max_usd: PAID when above 0. Also make the LLM version, if it cannot cost more.
        """
        files = []
        for name in (outgoing, incoming):
            path = self.paths.uploads / clean_name(name)
            if not path.is_file():
                raise ValueError(f"{name} was not uploaded. Drop it again.")
            files.append(path)
        with self._lock:
            self._refuse_if_busy()
            if check:
                self._heard.clear()
        self._begin(lambda: self._mix([str(f) for f in files], check, llm_max_usd),
                    kind="mix", steps=STEPS_WITH_LLM if llm_max_usd else STEPS,
                    llm_max_usd=llm_max_usd,
                    songs=[f.stem for f in files], files=[f.name for f in files])

    def start_llm(self, pair, max_usd):
        """PAID. Make the LLM version of a pair, if it cannot cost more than max_usd."""
        with self._lock:
            self._refuse_if_busy()  # before the slower price check
        out_id, in_id, tracks, analyses = loaded = llm_job.load_pair(self.paths, pair)
        for t in (out_id, in_id):
            if not mix_two.is_used(self.paths, t) and t not in self._heard:
                raise ValueError("Check the beat of both songs first: drop them on the start "
                                 "page and press Mix them.")
        llm_job.check_price(llm_job.quote(self.paths, pair, loaded), max_usd)
        self._begin(lambda: self._llm(pair, max_usd), kind="llm", steps=LLM_STEPS,
                    songs=[tracks[t]["title"] for t in (out_id, in_id)], llm_pair=pair,
                    pair=pair if self.paths.mix(pair, "baseline").exists() else None)

    def _refuse_if_busy(self):
        if self._state["status"] in ("working", "question"):
            raise Busy("Another mix is being made. Wait until it is ready.")

    def _begin(self, work, **state):
        # A full disk leaves half a mix behind, so look before starting.
        free = shutil.disk_usage(config.ROOT).free / 1e9
        if free < NEEDED_GB:
            raise ValueError(f"The disk is almost full: {free:.1f} GB is free and a new mix needs "
                             f"up to {NEEDED_GB} GB. Free some space and try again.")
        with self._lock:
            self._refuse_if_busy()
            self._names = {}
            self._state = {"status": "working", "step": 0, "step_started": time.time(), **state}
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            self._set(status="done", pair=work())
        except mix_two.NoPlan as error:
            self._set(status="failed", message=self._named(error.reason),
                      other_order=error.other_works, llm_pair="_to_".join(self._names),
                      can_check=any(not mix_two.is_used(self.paths, t) for t in self._names))
        except mix_two.Stop as error:
            self._set(status="failed", message=self._named(str(error)))
        except (Exception, SystemExit) as error:  # show it on the page, details in the terminal
            self._set(status="failed", message=f"Something went wrong. {type(error).__name__}: "
                                               f"{error}")
            traceback.print_exc()  # last: on a full disk even this can fail

    def _named(self, message):
        """The message with song names instead of IDs like dnb5, which the page never shows."""
        for track_id, name in self._names.items():
            message = re.sub(rf"\b{track_id}\b", lambda _: name, message)
        return message

    def _mix(self, files, check, llm_max_usd):
        paths = self.paths
        ids = mix_two.register(files, paths.tracks_csv)
        self._names = dict(zip(ids, self._state["songs"]))
        tracks, analyses = read_tracks(paths.tracks_csv), {}
        for number, t in enumerate(ids):
            self._set(step=1 + number)
            analyses[t] = mix_two.analyze(paths, t, tracks)
        self._set(step=3)
        for t in ids:
            if not mix_two.is_used(paths, t) and t not in self._heard:
                analyses[t] = (self._check if check else self._automatic)(t, analyses[t])
                self._heard.add(t)
        self._set(step=4)
        no_baseline = None
        try:
            mix_two.make_mixes(paths, analyses, ids, read_tracks(paths.tracks_csv))
        except mix_two.NoPlan as error:
            no_baseline = error  # the LLM has more freedom and may still find a place
        pair = "_to_".join(ids)
        if llm_max_usd:
            self._add_llm(pair, llm_max_usd)
        if no_baseline and not paths.mix(pair, "llm").exists():
            raise no_baseline
        self._set(step=len(self._state["steps"]) - 1)
        return self._prepare(pair, ids)

    def _add_llm(self, pair, max_usd):
        """PAID. The LLM version as part of a normal mix. If it fails, the other mixes stay."""
        self._set(step=5)
        try:
            offer = llm_job.quote(self.paths, pair)
            if self.paths.mix(pair, "llm").exists():
                return
            if offer["failed_before"] and not offer["paid"]:
                raise mix_two.Stop("The LLM found no valid plan for this pair before, so it was "
                                   "not asked and paid again. The button still can.")
            if offer["possible"] and offer["most_usd"] > max_usd:
                raise mix_two.Stop(f"The LLM was not asked, because it could cost "
                                   f"${offer['most_usd']:.2f}. Your limit is ${max_usd:.2f}.")
            self._ask_llm(pair, max_usd, lambda step: self._set(step=max(5, 4 + step)))
            self._set(llm_made=True)
        except (mix_two.Stop, ValueError) as error:
            self._set(llm_problem=self._named(str(error)))
        except (Exception, SystemExit) as error:
            self._set(llm_problem=f"Something went wrong. {type(error).__name__}: {error}")
            traceback.print_exc()

    def llm_problem(self, pair):
        """Why the last job made no LLM version of this pair, or None."""
        state = self.state()
        return state.get("llm_problem") if state.get("pair") == pair else None

    def _prepare(self, pair, ids):
        """Fill the cache, so the page opens the pair at once. Returns the pair."""
        pair_detail(self.paths, pair)
        for t in ids:
            track_peaks(self.paths, t)
            stem_peaks(self.paths, t)
        return pair

    def _llm(self, pair, max_usd):
        self._names = dict(zip(pair.split("_to_"), self._state["songs"]))
        ids = self._ask_llm(pair, max_usd, lambda step: self._set(step=step))
        self._set(step=3, llm_made=True)
        return self._prepare(pair, ids)

    def _ask_llm(self, pair, max_usd, on_step):
        """PAID. Plan and render the LLM version, showing every try on the page."""
        calls = []

        def on_attempt(record):
            calls.append(record)
            problem = " ".join(record["errors"])
            self._set(cost=llm_job.cost_text(calls), detail=self._named(
                f"Try {record['attempt']} was not accepted: {problem}" if problem
                else f"Try {record['attempt']} passed every rule."))
        return llm_job.make_llm_mix(self.paths, pair, max_usd, on_step, on_attempt)

    # ------------------------------------------------------------ the beat check

    def _automatic(self, track_id, analysis):
        """The final analysis without asking. A mark that leaves no drop at all is dropped."""
        if analysis["phrase_start_s"] is not None and not analysis["drops_bar"]:
            return mix_two.forget_mark(self.paths, track_id)
        return analysis

    def _check(self, track_id, analysis):
        """Ask on the page until the clicks are right. Returns the final analysis."""
        wav = read_tracks(self.paths.tracks_csv)[track_id]["wav"]
        while True:
            self._clicks = mix_two.write_clicks(analysis, wav, self.paths.qa / "clicks")
            self._answered.clear()
            self._number += 1
            self._set(status="question", question={
                "number": self._number, "title": wav.stem,
                "duration_s": analysis["duration_s"],
                "bar_seconds": analysis["downbeats"][1] - analysis["downbeats"][0],
                "drops_s": [analysis["downbeats"][bar] for bar in analysis["drops_bar"]],
                "suggested_s": [] if analysis["drops_bar"] else mix_two.likely_drops(analysis),
                "steady_s": steady_only(analysis), "doubts": mix_two.doubts(analysis)})
            self._answered.wait()
            answer = self._answer
            self._set(status="working", question=None)
            if answer["action"] == "stop":
                raise mix_two.Stop("Stopped. No mix was made. The analysis is kept, so the next "
                                   "try with these songs is quicker.")
            if answer["action"] == "right":
                return analysis
            analysis = mix_two.move_phrases(self.paths, track_id, analysis,
                                            new_phrase_start(analysis, answer))

    def answer(self, number, action, time_s=None, beats=None):
        """The user's answer to question `number`. A late or double click is refused."""
        with self._lock:
            question = self._state.get("question")
            if self._state["status"] != "question" or question["number"] != number:
                raise Busy("This question was already answered.")
            if action == "drop" and not (time_s is not None
                                         and 0 <= time_s < question["duration_s"]):
                raise ValueError("That moment is not inside the song.")
            if action == "drop" and question["steady_s"]:
                begin, end = question["steady_s"]
                if not begin <= time_s <= end:
                    raise ValueError(f"The beat is only steady from {mix_two.clock(begin)} to "
                                     f"{mix_two.clock(end)}. Mark a drop inside that part.")
            if action == "nudge" and beats not in (-1, 1):
                raise ValueError("The clicks can move by one beat at a time.")
            self._answer = {"action": action, "time_s": time_s, "beats": beats}
            # Marked here, so a second click cannot answer the same question again.
            self._state = {**self._state, "status": "working", "question": None}
        self._answered.set()

    def clicks(self, number):
        """The click file of the current question."""
        with self._lock:
            question = self._state.get("question")
            return self._clicks if question and question["number"] == number else None


def steady_only(analysis):
    """[start, end] when a drop may only be marked inside the steady part, else None.

    A grid from the drum hits (dnb/drum_grid.py) is never carried on outside that part.
    """
    report = analysis["grid_report"]
    if report.get("method") != "drum_hits" or report["usable_fraction"] >= 1:
        return None
    return [analysis["downbeats"][0], analysis["downbeats"][-2]]


def new_phrase_start(analysis, answer):
    """The time where a phrase starts, from what the user pressed.

    "drop":  they pressed when they heard a drop. A hand is easily a beat late, so the
             nearest BAR of the present grid is used.
    "nudge": beat 1 itself is wrong, so everything moves by one beat.
    """
    downbeats = analysis["downbeats"]
    bar = downbeats[1] - downbeats[0]
    if answer["action"] == "drop":
        return max(0.0, downbeats[0] + round((answer["time_s"] - downbeats[0]) / bar) * bar)
    later = min(analysis["phrase_origin_bar"] + 16, len(downbeats) - 2)
    return downbeats[later] + answer["beats"] * bar / 4

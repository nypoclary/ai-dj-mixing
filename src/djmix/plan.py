"""The transition plan: its JSON shape, its gain envelopes, and the span check.

A plan is a plain dict that can be written straight to JSON. The rule-based baseline
planner writes one; at step 6 the LLM writes one in exactly the same shape. The
renderer at step 3 is the only thing that reads it and turns it into audio.

Shape (schema_version "1"):

    {
      "schema_version": "1",
      "planner": "baseline",          # who wrote it
      "fallback": false,              # true if the LLM failed and the baseline was used
      "rationale": "...",             # short plain-language reason
      "pair": "t01_to_t02",
      "outgoing": {
        "track_id": "t01",
        "wav": "data/tracks_wav/Song1.wav",
        "bpm": 127.66,
        "key": null,                  # filled in at step 4
        "cue_s": 197.72,              # transition START, in ORIGINAL track seconds
        "level_gain": 1.0,            # loudness match, 0..1
        "lufs": -18.7
      },
      "incoming": {
        ... same, plus ...
        "time_stretch_ratio": 1.0106  # only the incoming track is ever stretched
      },
      "transition": {
        "length_bars": 16, "lead_in_bars": 8, "lead_out_bars": 8,
        "bar_seconds": 1.880, "length_seconds": 30.08
      },
      "gains": {
        "outgoing": {"drums": [[0, 1.0], [16, 0.0]], "bass": [...], ...},
        "incoming": {...}
      }
    }

TIMEBASE. Every time in a plan is in ORIGINAL, UN-STRETCHED track seconds. The renderer
applies the stretch itself. Keeping plan times original means a plan can be read against
the track's own downbeat list and checked by hand.

GAIN ENVELOPES. A list of [bar, gain] breakpoints. `bar` counts from the START of the
transition: bar 0 is the first downbeat of the transition, bar 16 is the end of a 16-bar
transition. Negative bars reach back into the lead-in. Between two breakpoints the gain
moves in a straight line.

  TWO BREAKPOINTS ON THE SAME BAR MEAN AN INSTANT STEP.
  [[0, 1.0], [8, 1.0], [8, 0.0], [16, 0.0]] holds at 1.0 until bar 8, then jumps
  straight to 0.0 and stays there. This is how the bass swap is written: a crossfade
  would put two basses at part gain at the same time, which the rules forbid.
  At the shared bar the LATER value wins, so the gain at bar 8 is 0.0.

  A step like that is a discontinuity in the waveform and will CLICK if it is applied
  literally. The renderer (step 3) must ramp across a few milliseconds at each step.
  The plan says WHAT should happen; smoothing it is the renderer's job.
"""
import json
import re
from pathlib import Path

from djmix import config
from djmix.tempo import bar_seconds

SCHEMA_VERSION = "1"
STEM_NAMES = ("drums", "bass", "other", "vocals")
ROLES = ("outgoing", "incoming")


# ---------------------------------------------------------------- gain envelopes

def gain_at(envelope, bar):
    """Return the gain at a bar position, following the rules in the module docstring.

    envelope: list of [bar, gain] breakpoints, sorted by bar.
    bar:      bar position relative to the start of the transition (may be fractional).

    Before the first breakpoint the first gain is held; after the last, the last.
    Where two breakpoints share a bar, the later one wins (an instant step).
    """
    if not envelope:
        raise ValueError("Empty gain envelope: it must have at least one breakpoint.")

    points = [(float(b), float(g)) for b, g in envelope]
    bar = float(bar)

    first_bar = points[0][0]
    if bar < first_bar:
        # Before the envelope starts, the first value is held (this is the lead-in).
        return points[0][1]
    if bar == first_bar:
        # A step can sit ON the first bar, e.g. a bass swap at bar 0 meaning "the
        # incoming bass is there from the very start". The "later value wins" rule
        # applies here too, so take the last breakpoint at this bar, not the first.
        value = points[0][1]
        for point_bar, point_gain in points:
            if point_bar != first_bar:
                break
            value = point_gain
        return value
    if bar >= points[-1][0]:
        return points[-1][1]

    # Walk to the segment containing `bar`. Scanning from the right makes the
    # "later value wins" rule fall out naturally at a shared bar.
    for i in range(len(points) - 1, 0, -1):
        left_bar, left_gain = points[i - 1]
        right_bar, right_gain = points[i]
        if left_bar <= bar <= right_bar:
            if right_bar == left_bar:
                return right_gain  # instant step: the later breakpoint wins
            fraction = (bar - left_bar) / (right_bar - left_bar)
            return left_gain + fraction * (right_gain - left_gain)
    return points[-1][1]


def envelope_bars(envelope):
    """Return the sorted, de-duplicated bar positions used by an envelope."""
    return sorted({float(b) for b, _ in envelope})


def step_bars(envelope):
    """Return the bars where the envelope steps instantly (two breakpoints, one bar).

    The renderer uses this to know where it must ramp to avoid a click.
    """
    seen, steps = set(), []
    for bar, _ in envelope:
        bar = float(bar)
        if bar in seen and bar not in steps:
            steps.append(bar)
        seen.add(bar)
    return steps


# ---------------------------------------------------------------- the span check

def required_span(plan, role):
    """Return (start_s, end_s) of the audio one track must supply, in ORIGINAL seconds.

    outgoing: lead-in bars before the cue, then the transition. It stops at the end of
              the transition, because after that the outgoing track is silent.
    incoming: the transition, then the lead-out bars. It starts at its cue.

    For the incoming track the span is measured in its OWN original seconds, so the
    bars are its own bar length, not the outgoing track's. The renderer then stretches
    that audio to the outgoing track's tempo.
    """
    if role not in ROLES:
        raise ValueError(f'Unknown role "{role}". Use "outgoing" or "incoming".')

    transition = plan["transition"]
    length_bars = transition["length_bars"]
    side = plan[role]
    one_bar = bar_seconds(side["bpm"])
    cue = float(side["cue_s"])

    if role == "outgoing":
        start = cue - transition["lead_in_bars"] * one_bar
        end = cue + length_bars * one_bar
    else:
        start = cue
        end = cue + (length_bars + transition["lead_out_bars"]) * one_bar
    return start, end


def check_spans_against_stems(plan, stem_regions):
    """Check every span a plan needs is inside the stems that were actually separated.

    stem_regions: {track_id: (region_start_s, region_end_s)} from the cached meta.json
                  files. Only the transition regions were separated (v0 limitation), so
                  a plan that asks for audio outside them cannot be rendered.

    Returns a list of plain-language errors, empty when everything fits.

    This is checked on the ORIGINAL times, before any stretch. Stretching changes how
    long the audio lasts in the OUTPUT, but it reads the same original seconds from the
    stem files, so the original span is what has to be in range.
    """
    errors = []
    for role in ROLES:
        track_id = plan[role]["track_id"]
        if track_id not in stem_regions:
            errors.append(
                f"{role} track {track_id} has no separated stems. "
                f"Run: python scripts/separate_all.py --tracks {track_id}"
            )
            continue

        region_start, region_end = stem_regions[track_id]
        start, end = required_span(plan, role)

        if start < region_start - 1e-6:
            errors.append(
                f"{role} track {track_id} needs audio from {start:.2f}s but its stems "
                f"start at {region_start:.2f}s (short by {region_start - start:.2f}s). "
                f"Move the cue point later, or shorten the transition."
            )
        if end > region_end + 1e-6:
            errors.append(
                f"{role} track {track_id} needs audio up to {end:.2f}s but its stems "
                f"end at {region_end:.2f}s (short by {end - region_end:.2f}s). "
                f"Move the cue point earlier, or shorten the transition."
            )
    return errors


def stem_regions_from_cache(track_ids):
    """Read {track_id: (start_s, end_s)} from the cached stem meta.json files.

    A track separated as two regions (head and tail) has two entries to choose from;
    this returns the WIDEST span available per track, which is what a span check needs
    to be generous about. A plan that straddles the gap between head and tail is caught
    by load time instead, because no single region covers it.
    """
    regions = {}
    for track_id in track_ids:
        folder = config.STEMS_DIR / track_id
        if not folder.exists():
            continue
        spans = []
        for meta_file in folder.glob("*/meta.json"):
            meta = json.loads(meta_file.read_text())
            spans.append((meta["region"]["start_s"], meta["region"]["end_s"]))
        if spans:
            regions[track_id] = (min(s for s, _ in spans), max(e for _, e in spans))
    return regions


def stem_region_spans(track_id):
    """Return every separated region for one track, as a list of (start_s, end_s)."""
    folder = config.STEMS_DIR / track_id
    spans = []
    for meta_file in sorted(folder.glob("*/meta.json")):
        meta = json.loads(meta_file.read_text())
        spans.append((meta["region"]["start_s"], meta["region"]["end_s"]))
    return sorted(spans)


def check_span_in_one_region(plan, role):
    """Check a span sits inside ONE separated region, not spread across two.

    stem_regions_from_cache() takes the widest span per track, so a plan asking for
    audio in the GAP between t01's head (0-120 s) and tail (126.4-246.4 s) would slip
    through. This catches that: the renderer loads one region's stem files, so the whole
    span has to be inside a single region.
    """
    track_id = plan[role]["track_id"]
    start, end = required_span(plan, role)
    for region_start, region_end in stem_region_spans(track_id):
        if start >= region_start - 1e-6 and end <= region_end + 1e-6:
            return None
    spans = ", ".join(f"{s:.1f}-{e:.1f}s" for s, e in stem_region_spans(track_id))
    return (
        f"{role} track {track_id} needs {start:.2f}-{end:.2f}s, which is not inside any "
        f"single separated region (regions: {spans}). The renderer reads one region, so "
        f"the whole span must fit in one."
    )


# ---------------------------------------------------------------- validation (basic)

def check_plan_shape(plan):
    """Check the plan has the fields the renderer needs. Returns a list of errors.

    This is a SHAPE check only: are the fields there, are the numbers in range.
    The full rule validator (downbeat starts, one bass at full gain, no vocal overlap)
    is step 5. This exists so step 2 and step 3 fail with a clear message rather than
    a KeyError deep inside the renderer.
    """
    errors = []

    if plan.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f'schema_version is {plan.get("schema_version")!r}, expected {SCHEMA_VERSION!r}.'
        )

    transition = plan.get("transition")
    if not isinstance(transition, dict):
        errors.append("transition section is missing.")
        return errors  # nothing else can be checked without it

    for field in ("length_bars", "lead_in_bars", "lead_out_bars"):
        if field not in transition:
            errors.append(f"transition.{field} is missing.")
    if transition.get("length_bars") not in config.ALLOWED_LENGTHS_BARS:
        errors.append(
            f'transition.length_bars is {transition.get("length_bars")}, '
            f"but only {list(config.ALLOWED_LENGTHS_BARS)} are allowed."
        )

    for role in ROLES:
        side = plan.get(role)
        if not isinstance(side, dict):
            errors.append(f"{role} section is missing.")
            continue
        for field in ("track_id", "bpm", "cue_s", "level_gain"):
            if field not in side:
                errors.append(f"{role}.{field} is missing.")
        gain = side.get("level_gain")
        if gain is not None and not 0.0 <= float(gain) <= 1.0:
            errors.append(f"{role}.level_gain is {gain}, but gains must be between 0 and 1.")
        bpm = side.get("bpm")
        if bpm is not None and float(bpm) <= 0:
            errors.append(f"{role}.bpm is {bpm}, which is not a real tempo.")

    if "time_stretch_ratio" not in plan.get("incoming", {}):
        errors.append("incoming.time_stretch_ratio is missing.")

    gains = plan.get("gains")
    if not isinstance(gains, dict):
        errors.append("gains section is missing.")
        return errors

    for role in ROLES:
        role_gains = gains.get(role)
        if not isinstance(role_gains, dict):
            errors.append(f"gains.{role} is missing.")
            continue
        for stem in STEM_NAMES:
            envelope = role_gains.get(stem)
            if not envelope:
                errors.append(f"gains.{role}.{stem} is missing or empty.")
                continue
            bars = [float(b) for b, _ in envelope]
            if bars != sorted(bars):
                errors.append(f"gains.{role}.{stem} breakpoints are not in bar order.")
            for _, value in envelope:
                if not 0.0 <= float(value) <= 1.0:
                    errors.append(
                        f"gains.{role}.{stem} has gain {value}, "
                        "but gains must be between 0 and 1."
                    )
    return errors


# ---------------------------------------------------------------- read and write

def save_plan(plan, path):
    """Write a plan to a JSON file, making the folder if needed.

    Plain json.dumps(indent=2) puts every number of a [bar, gain] breakpoint on its own
    line, which turns one envelope into 20+ lines and makes a plan hard to read by eye.
    These files are meant to be checked by hand, so each breakpoint pair is collapsed
    back onto one line afterwards. The result is still ordinary, valid JSON.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan, indent=2)
    text = _collapse_number_pairs(text)
    path.write_text(text)
    return path


def _collapse_number_pairs(text):
    """Put each [number, number] pair back on a single line."""
    pattern = re.compile(r"\[\s*\n\s*(-?[\d.eE+]+),\s*\n\s*(-?[\d.eE+]+)\s*\n\s*\]")
    return pattern.sub(lambda m: f"[{m.group(1)}, {m.group(2)}]", text)


def load_plan(path):
    """Read a plan from a JSON file."""
    return json.loads(Path(path).read_text())

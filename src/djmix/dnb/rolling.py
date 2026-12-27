"""The D&B baseline: the "rolling transition" of Vande Veire & De Bie (2018).

    From raw audio to a seamless mix: creating an automated DJ system for Drum and Bass.
    EURASIP Journal on Audio, Speech, and Music Processing 2018:13, sections 4.2.3 and 4.3.
    https://doi.org/10.1186/s13636-018-0134-8

What the paper says, and what is done here:
  - The new track starts 16 bars before one of its drops. The same here. The paper does not
    say which drop, so the first one with enough room is used.
  - The old track's cue is 32 bars before its high section ends. The same here, but moved
    later to the next 16-bar line if needed, because rules_dnb.yaml only allows those.
  - 16 bars fade in, then 16 bars fade out. The same here.
  - The bass switches between the two halves, so it lands on the drop. The same here.
  - The paper switches bass and treble with EQ filters. Here stems are faded instead, with
    the same recipe as the LLM's plans, so a comparison shows the choices and not the fades.

This is BASED ON the paper, not a copy of its system. The paper also has "double drop" and
"relaxed" transitions, which are not built here.
"""
from djmix.dnb.planner import build_plan, switch_envelopes
from djmix.dnb.profile import PROFILE

PLANNER_NAME = "dnb_rolling"


def find_high_ends(analysis, profile=None):
    """Phrase lines where a high section ends: find_drops() with before and after swapped."""
    profile = PROFILE if profile is None else profile
    limits, phrase = profile["drop"], profile["rolling"]["phrase_bars"]
    both = [b and d for b, d in zip(analysis["bass_active"], analysis["drums_active"])]
    first = analysis["phrase_origin_bar"] + 16  # 16 bars must fit before the line
    return [bar for bar in range(first, len(both) + 1, phrase)
            if sum(both[bar - 16:bar]) >= limits["min_active_bars_of_16"]
            and sum(both[bar:bar + 4]) <= limits["max_active_bars_before"]]


def rolling_cues(outgoing, incoming):
    """Return (outgoing cue bar, incoming cue bar). Raises ValueError if none fits."""
    fade_in = PROFILE["rolling"]["fade_in_bars"]
    length = fade_in + PROFILE["rolling"]["fade_out_bars"]
    lead_in, lead_out = (PROFILE["excerpt"][k] for k in ("min_lead_in_bars", "lead_out_bars"))
    line, origin = PROFILE["style"]["phrase_bars"], outgoing["phrase_origin_bar"]

    n_in = len(incoming["downbeats"]) - 1
    starts = [d - fade_in for d in incoming["drops_bar"]
              if d >= fade_in and d - fade_in + length + lead_out <= n_in]
    if not starts:
        raise ValueError(f"{incoming['track_id']} has no drop with {fade_in} bars before it "
                         f"and {length - fade_in + lead_out} after it "
                         f"(drops at bars {incoming['drops_bar']}).")

    n_out, ends = len(outgoing["downbeats"]) - 1, find_high_ends(outgoing)
    cues = []
    for end in ends:
        cue = end - length
        cue += (origin - cue) % line  # later, to the next allowed line (0 if already on one)
        if (cue >= lead_in and cue + length <= n_out
                and sum(outgoing["bass_active"][cue:cue + 4]) >= 3):
            cues.append(cue)
    if not cues:
        raise ValueError(f"{outgoing['track_id']} has no high section that ends about "
                         f"{length} bars after an allowed cue "
                         f"({f'they end at bars {ends}' if ends else 'none was found'}).")
    return cues[-1], starts[0]


def make_rolling_plan(outgoing, incoming, tracks):
    """The baseline plan: 16 bars in, the bass switch on the drop, 16 bars out."""
    switch = PROFILE["rolling"]["fade_in_bars"]
    length = switch + PROFILE["rolling"]["fade_out_bars"]
    out_bar, in_bar = rolling_cues(outgoing, incoming)
    rationale = (
        f"Rolling transition, based on Vande Veire & De Bie (2018). {incoming['track_id']} "
        f"starts at its bar {in_bar}, {switch} bars before its drop. {outgoing['track_id']} "
        f"leaves from its bar {out_bar}. The bass switches on the drop, at transition bar "
        f"{switch}, and {outgoing['track_id']} fades out over the last {length - switch} bars.")
    return build_plan(outgoing, incoming, tracks, out_bar, in_bar, length, switch,
                      switch_envelopes(length, switch), PLANNER_NAME, rationale)

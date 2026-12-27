"""The FIRST, hand-written D&B baseline, plus the plan parts that every planner shares.

On 27 December 2026 rolling.py (based on a published method) replaced it as the baseline.
make_dnb_plan() is kept so its saved plans and mixes can still be explained and rebuilt.

The shape of every mix:
  - The incoming track's drop lands exactly where the transition ends.
  - The outgoing track leaves from the latest phrase line that starts with its main
    bassline playing and still has enough audio.
  - Halfway: the outgoing vocals are gone, and the incoming vocals may start.
  - 8 bars before the end: the outgoing bass cuts and the incoming bass takes over. The
    incoming track is still in its build-up there, so the low end is thin ON PURPOSE for
    8 bars (11 s), and then the drop hits. This is what avoids a double drop.
"""
from pathlib import Path

from djmix import config
from djmix.dnb.profile import PROFILE, RULES
from djmix.plan import SCHEMA_VERSION
from djmix.planners.baseline import integrated_lufs, level_gains_from_lufs
from djmix.tempo import tempo_gap_check

PLANNER_NAME = "dnb_baseline"
# Below this much total slip over the excerpt, stretching would only add artefacts.
IGNORE_STRETCH_MS = 3.0


def dnb_envelopes(length_bars):
    """Gain envelopes, in the format of djmix.plan. A repeated bar is an instant step."""
    half, swap, end = length_bars // 2, length_bars - 8, length_bars
    return {
        "outgoing": {
            "drums": [[0, 1.0], [half, 1.0], [end, 0.0]],
            "bass": [[0, 1.0], [swap, 1.0], [swap, 0.0], [end, 0.0]],
            # The upper layer of a D&B bassline often sits in "other", so it leaves
            # by the time the bass is swapped.
            "other": [[0, 1.0], [half, 1.0], [swap, 0.0], [end, 0.0]],
            "vocals": [[0, 1.0], [half - 2, 1.0], [half, 0.0], [end, 0.0]],
        },
        "incoming": {
            "drums": [[0, 0.0], [half, 1.0], [end, 1.0]],
            "bass": [[0, 0.0], [swap, 0.0], [swap, 1.0], [end, 1.0]],
            "other": [[0, 0.0], [half, 0.7], [swap, 1.0], [end, 1.0]],
            "vocals": [[0, 0.0], [half, 0.0], [half + 1, 1.0], [end, 1.0]],
        },
    }


def switch_envelopes(length, switch):
    """Gain envelopes around a bass switch at any bar. Shared by the baseline and the LLM.

    The outgoing melody layer is gone by the switch, and vocals hand over halfway. With
    length 32 and switch 24 the result is identical to dnb_envelopes(32).
    """
    half = length // 2
    fade = min(half, switch - 8)  # the melody layers cross between here and the switch

    def tidy(points):
        """Drop exact repeats, which mean nothing and could look like a step."""
        return [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]

    incoming_other = [[0, 0.0], [fade, 0.7], [switch, 1.0], [length, 1.0]]
    if fade == 0:
        incoming_other = [[0, 0.0], [switch, 1.0], [length, 1.0]]
    return {
        "outgoing": {
            "drums": [[0, 1.0], [half, 1.0], [length, 0.0]],
            "bass": tidy([[0, 1.0], [switch, 1.0], [switch, 0.0], [length, 0.0]]),
            "other": tidy([[0, 1.0], [fade, 1.0], [switch, 0.0], [length, 0.0]]),
            "vocals": [[0, 1.0], [half - 2, 1.0], [half, 0.0], [length, 0.0]],
        },
        "incoming": {
            "drums": [[0, 0.0], [half, 1.0], [length, 1.0]],
            "bass": tidy([[0, 0.0], [switch, 0.0], [switch, 1.0], [length, 1.0]]),
            "other": tidy(incoming_other),
            "vocals": [[0, 0.0], [half, 0.0], [half + 1, 1.0], [length, 1.0]],
        },
    }


def lead_in_for(cue_bar):
    """Bars of the outgoing track before the mix: 48, or 32 when the cue is too early for 48."""
    excerpt = PROFILE["excerpt"]
    full = excerpt["lead_in_bars"]
    return full if cue_bar >= full else excerpt["min_lead_in_bars"]


def choose_cues(outgoing, incoming, length, lead_in, lead_out, phrase):
    """Return (outgoing cue bar, incoming cue bar). Raises ValueError if none fits."""
    n_in = len(incoming["downbeats"]) - 1
    drops = [d for d in incoming["drops_bar"] if d >= length and d + lead_out <= n_in]
    if not drops:
        raise ValueError(f"{incoming['track_id']} has no drop with {length} bars before it "
                         f"and {lead_out} after it (drops at bars {incoming['drops_bar']}).")
    n_out = len(outgoing["downbeats"]) - 1
    lines = [b for b in range(outgoing["phrase_origin_bar"], n_out, phrase)
             if b >= lead_in and b + length <= n_out
             and sum(outgoing["bass_active"][b:b + 4]) >= 3]
    if not lines:
        raise ValueError(f"{outgoing['track_id']} has no phrase line with its bassline "
                         f"playing, {lead_in} bars before it and {length} after it.")
    return lines[-1], drops[0] - length


def loudest_phrase_lufs(wav, analysis, first_bar, last_bar, phrase):
    """LUFS of the loudest phrase in a span, so drops are matched with drops."""
    downbeats = analysis["downbeats"]
    return max(integrated_lufs(wav, downbeats[b], downbeats[b + phrase])
               for b in range(first_bar, last_bar - phrase + 1, phrase))


def make_dnb_plan(outgoing, incoming, tracks, length_bars=None):
    """The first baseline: cues from choose_cues, bass swap 8 bars before the end."""
    length = length_bars or RULES["default_length_bars"]
    out_bar, in_bar = choose_cues(outgoing, incoming, length,
                                  PROFILE["excerpt"]["min_lead_in_bars"],
                                  PROFILE["excerpt"]["lead_out_bars"],
                                  PROFILE["style"]["phrase_bars"])
    out_id, in_id = outgoing["track_id"], incoming["track_id"]
    rationale = (
        f"{in_id}'s drop (its bar {in_bar + length}) lands where the {length}-bar "
        f"transition ends. {out_id} leaves from its bar {out_bar}. The bass swaps "
        f"instantly at transition bar {length - 8}, during {in_id}'s build-up, so there "
        f"is only one bassline and no double drop.")
    return build_plan(outgoing, incoming, tracks, out_bar, in_bar, length, length - 8,
                      dnb_envelopes(length), PLANNER_NAME, rationale)


def build_plan(outgoing, incoming, tracks, out_bar, in_bar, length, swap, gains_by_stem,
               planner, rationale):
    """Turn the musical choices into a full plan. Shared by the baseline and the LLM."""
    phrase = PROFILE["style"]["phrase_bars"]
    lead_in = lead_in_for(out_bar)
    lead_out = PROFILE["excerpt"]["lead_out_bars"]
    out_id, in_id = outgoing["track_id"], incoming["track_id"]

    gap = tempo_gap_check(outgoing["bpm"], incoming["bpm"], out_id, in_id,
                          RULES["max_tempo_gap_pct"])
    if not gap["ok"]:
        raise ValueError(gap["error"])

    bar_s = 240.0 / outgoing["bpm"]
    slip_ms = abs(gap["stretch_ratio"] - 1.0) * (length + lead_out) * bar_s * 1000
    ratio = 1.0 if slip_ms < IGNORE_STRETCH_MS else gap["stretch_ratio"]

    out_wav, in_wav = Path(tracks[out_id]["wav"]), Path(tracks[in_id]["wav"])
    lufs = {
        "outgoing": loudest_phrase_lufs(out_wav, outgoing, out_bar - lead_in,
                                        out_bar + length, phrase),
        "incoming": loudest_phrase_lufs(in_wav, incoming, in_bar,
                                        in_bar + length + lead_out, phrase),
    }
    gains = level_gains_from_lufs(lufs["outgoing"], lufs["incoming"])

    def side(role, analysis, wav, cue_bar):
        return {
            "track_id": analysis["track_id"],
            "wav": wav.resolve().relative_to(config.ROOT).as_posix(),
            "bpm": round(analysis["bpm"], 4),
            "bar_seconds": round(240.0 / analysis["bpm"], 6),
            "tempo_method": "steady_grid_repair",
            "key": None,
            "cue_s": analysis["downbeats"][cue_bar],
            "cue_downbeat_index": cue_bar,
            "phrase_origin_bar": analysis["phrase_origin_bar"],
            "beat_one_position": analysis["beat_one_position_used"],
            "beat_one_confidence": analysis["beat_one"]["confidence"],
            "beat_one_manual_shift": analysis["manual_shift"],
            **({"phrase_start_s": analysis["phrase_start_s"]}
               if analysis.get("phrase_start_s") is not None else {}),
            "vocal_active_bars": analysis["vocal_active"][cue_bar:cue_bar + length],
            "level_gain": round(gains[role], 4),
            "lufs": round(lufs[role], 2),
        }

    plan = {
        "schema_version": SCHEMA_VERSION,
        "planner": planner,
        "profile": "dnb (provisional)",
        "fallback": False,
        "rationale": rationale,
        "pair": f"{out_id}_to_{in_id}",
        "outgoing": side("outgoing", outgoing, out_wav, out_bar),
        "incoming": side("incoming", incoming, in_wav, in_bar),
        "transition": {
            "length_bars": length, "lead_in_bars": lead_in, "lead_out_bars": lead_out,
            "bass_swap_bar": swap,
            "bar_seconds": round(bar_s, 6), "length_seconds": round(length * bar_s, 3),
            "tempo_gap_pct": round(gap["gap_pct"], 4),
        },
        "gains": gains_by_stem,
    }
    plan["incoming"]["time_stretch_ratio"] = round(ratio, 6)
    return plan

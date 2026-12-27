"""List how an LLM plan differs from the baseline plan for the same pair."""
from djmix.dnb.validate_dnb import low_end_gaps


def facts(plan, analyses):
    """The choices in a plan and what follows from them, as {name: text}."""
    out, inc, move = plan["outgoing"], plan["incoming"], plan["transition"]
    cue_in, length = inc["cue_downbeat_index"], move["length_bars"]
    bar_s, lead = move["bar_seconds"], move["lead_in_bars"]
    clock = lambda bar: "{:d}:{:04.1f}".format(*divmod_seconds((lead + bar) * bar_s))
    drops = [d - cue_in for d in analyses[inc["track_id"]]["drops_bar"]
             if 0 <= d - cue_in <= length + move["lead_out_bars"]]
    gaps = [f"bars {a}-{b}" + (" (build-up)" if up else "")
            for a, b, up in low_end_gaps(plan, analyses)]
    return {
        "Outgoing cue": f"bar {out['cue_downbeat_index']} ({out['cue_s']:.1f} s in "
                        f"{out['track_id']})",
        "Incoming cue": f"bar {cue_in} ({inc['cue_s']:.1f} s in {inc['track_id']})",
        "Length": f"{length} bars ({move['length_seconds']:.1f} s)",
        "Bass switch": f"transition bar {move['bass_swap_bar']} "
                       f"(mix time {clock(move['bass_swap_bar'])})",
        "Incoming drop": ", ".join(f"transition bar {d} (mix time {clock(d)})"
                                   for d in drops) or "none in the excerpt",
        "Transition ends": f"mix time {clock(length)}",
        "No bassline": ", ".join(gaps) or "never",
        "Level gains": f"{out['level_gain']} / {inc['level_gain']}",
    }


def divmod_seconds(seconds):
    """75.31 -> (1, 15.3)."""
    minutes = int(round(seconds, 1) // 60)
    return minutes, round(seconds, 1) - 60 * minutes


def compare(llm_plan, baseline_plan, analyses):
    """Rows of (name, baseline, LLM, "same" or "different"). baseline_plan may be None."""
    if baseline_plan is None:
        return [(k, "no plan", value, "") for k, value in facts(llm_plan, analyses).items()]
    ours, base = facts(llm_plan, analyses), facts(baseline_plan, analyses)
    return [(k, base[k], ours[k], "same" if base[k] == ours[k] else "different")
            for k in base]

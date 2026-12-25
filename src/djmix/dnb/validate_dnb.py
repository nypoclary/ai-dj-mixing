"""Check a D&B plan: the shared validator with D&B values, plus the D&B style rules."""
from djmix.dnb.profile import PROFILE, RULES
from djmix.plan import gain_at, step_bars
from djmix.validate import validate


def validate_dnb(plan, analyses):
    """Return (errors, warnings). analyses: {track_id: result of analyze_track}."""
    downbeats = {t: a["downbeats"] for t, a in analyses.items()}
    errors = validate(plan, downbeats, RULES)
    if any("transition" in e and "missing" in e for e in errors):
        return errors, []
    warnings = []
    style, move = PROFILE["style"], plan["transition"]
    phrase, length = style["phrase_bars"], move["length_bars"]

    if length % phrase:
        errors.append(f"A {length}-bar transition does not end on a {phrase}-bar line.")
    for role in ("outgoing", "incoming"):
        side = plan[role]
        track = analyses[side["track_id"]]
        cue = side["cue_downbeat_index"]
        if (cue - track["phrase_origin_bar"]) % phrase:
            errors.append(f"{role} {side['track_id']} starts at bar {cue}, which is not on "
                          f"a {phrase}-bar phrase line.")
        if abs(track["downbeats"][cue] - side["cue_s"]) > 0.001:
            errors.append(f"{role} cue time does not match its bar number {cue}.")
        if track["beat_one"]["confidence"] != "high" and not track["manual_shift"]:
            warnings.append(f"Beat 1 of {side['track_id']} has only "
                            f"{track['beat_one']['confidence']} confidence.")

    # No double drop: outgoing bass must be fully gone before the incoming drop.
    incoming = analyses[plan["incoming"]["track_id"]]
    in_cue = plan["incoming"]["cue_downbeat_index"]
    for drop in incoming["drops_bar"]:
        bar = drop - in_cue
        if 0 <= bar < length and gain_at(plan["gains"]["outgoing"]["bass"], bar) > 0:
            errors.append(f"Double drop: {incoming['track_id']} drops at transition bar "
                          f"{bar} while the outgoing bass is still up.")

    swaps = step_bars(plan["gains"]["incoming"]["bass"])
    for swap in swaps:
        if swap % style["bass_swap_multiple_bars"]:
            errors.append(f"The bass swap at bar {swap:g} is not on a "
                          f"{style['bass_swap_multiple_bars']}-bar line.")
    errors += low_end_errors(plan, analyses)
    warnings += thin_low_end(plan, analyses)
    return errors, warnings


def thin_low_end(plan, analyses):
    """Warn about bars where the track holding the bass is not playing its bassline."""
    length, found = plan["transition"]["length_bars"], []
    for role in ("outgoing", "incoming"):
        track_id, cue = plan[role]["track_id"], plan[role]["cue_downbeat_index"]
        flags = analyses[track_id]["bass_active"][cue:cue + length]
        bars = [bar for bar, playing in enumerate(flags) if not playing
                and gain_at(plan["gains"][role]["bass"], bar + 0.5) > 0]
        if bars:
            found.append(f"Thin low end: {track_id} holds the bass but its main bassline "
                         f"is not playing in {len(bars)} of {length} transition bars "
                         f"({', '.join(map(str, bars))}).")
    return found


def solid(flags, min_run):
    """Copy of flags in which runs of True shorter than min_run bars become False."""
    result, bar = list(flags), 0
    while bar < len(result):
        end = bar
        while end < len(result) and result[end] == result[bar]:
            end += 1
        if result[bar] and end - bar < min_run:
            result[bar:end] = [False] * (end - bar)
        bar = end
    return result


def low_end_gaps(plan, analyses):
    """Stretches with no bassline. Returns [(first bar, last bar, is a build-up)].

    Bars count from the start of the transition. A gap still open when the transition ends
    is followed into the incoming track, because the listener hears it as one gap.
    """
    min_run = PROFILE["low_end"]["min_bassline_run_bars"]
    length, gains = plan["transition"]["length_bars"], plan["gains"]
    playing, cues = {}, {}
    for role in ("outgoing", "incoming"):
        track = analyses[plan[role]["track_id"]]
        cues[role] = plan[role]["cue_downbeat_index"]
        playing[role] = solid(track["bass_active"], min_run)[cues[role]:]

    def has_bass(bar):
        for role in ("outgoing", "incoming"):
            if role == "outgoing" and bar >= length:
                continue
            if (bar < len(playing[role]) and playing[role][bar]
                    and gain_at(gains[role]["bass"], bar + 0.5) > 0):
                return True
        return False

    drops = {d - cues["incoming"] for d in analyses[plan["incoming"]["track_id"]]["drops_bar"]}
    gaps, bar, end = [], 0, length + plan["transition"]["lead_out_bars"]
    while bar < length:
        if has_bass(bar):
            bar += 1
            continue
        first = bar
        while bar < end and not has_bass(bar):
            bar += 1
        # The flags are per bar, so a drop may show up one bar after the gap closes.
        gaps.append((first, bar - 1, bar in drops or bar + 1 in drops))
    return gaps


def low_end_errors(plan, analyses):
    """Reject long gaps without a bassline, unless they are a short build-up to a drop."""
    limits, errors = PROFILE["low_end"], []
    for first, last, buildup in low_end_gaps(plan, analyses):
        bars = last - first + 1
        limit = limits["max_buildup_bars" if buildup else "max_accidental_gap_bars"]
        if bars > limit:
            kind = ("the build-up before the incoming drop has no bassline"
                    if buildup else "there is no bassline, and no drop follows it,")
            errors.append(f"Low-end gap: {kind} for {bars} bars (transition bars {first} to "
                          f"{last}); at most {limit} are allowed. Change the bass switch, "
                          f"the length or a cue.")
    return errors

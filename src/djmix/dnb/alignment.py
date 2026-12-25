"""Check that the two tracks' drums land together in a rendered D&B mix.

Two measurements, both on the raw drum stems as placed by the renderer:
  1. Each track's kick attacks against the output bar grid. The difference between the two
     tracks is the misalignment. It works even though the two patterns differ.
  2. Cross-correlation of the two drum parts, as for house, but searching only 40 ms.
     It is a cross-check: D&B patterns differ, so it can lock onto the wrong hit.
Neither can tell whether beat 1 is right. Drums that are 2 beats out still line up.
"""
import numpy as np

from djmix.dnb.beat_one import kick_offset_s
from djmix.dnb.profile import PROFILE
from djmix.render import best_lag, drum_envelope


def check_dnb_alignment(plan, result):
    """Return both measurements and a verdict: PASS, WARN, FAIL or CHECK BY EAR."""
    limits, move = PROFILE["alignment"], plan["transition"]
    rate, bar = result["sample_rate"], move["bar_seconds"]
    start = int(round(move["lead_in_bars"] * bar * rate))
    drums = {role: result["_parts"][role]["raw_drums"] for role in ("outgoing", "incoming")}

    offsets, spreads, counts = {}, {}, {}
    for role, audio in drums.items():
        grid = np.arange(int(len(audio) / rate / bar)) * bar
        offset, spread, counts[role] = kick_offset_s(audio.mean(axis=1), rate, grid)
        offsets[role] = None if spread is None else offset * 1000
        spreads[role] = None if spread is None else round(spread * 1000, 1)

    # best_lag works on envelopes at 1000 samples per second.
    out_env = drum_envelope(drums["outgoing"][start:], rate)
    in_env = drum_envelope(drums["incoming"], rate)
    steps = int(round(move["length_bars"] * bar * 1000))
    lags = [best_lag(out_env, in_env, a, b, max_lag_ms=limits["max_lag_ms"])
            for a, b in ((0, steps // 2), (steps // 2, steps))]

    if None in offsets.values():
        difference, verdict = None, "CHECK BY EAR"
    else:
        difference = offsets["incoming"] - offsets["outgoing"]
        size = abs(difference)
        verdict = ("FAIL" if size > limits["fail_ms"]
                   else "WARN" if size > limits["warn_ms"] else "PASS")
        # A confident correlation that says otherwise must not be hidden.
        if verdict == "PASS" and any(lag is not None and abs(lag) > limits["warn_ms"]
                                     for lag, _ in lags):
            verdict = "CHECK BY EAR"
    return {
        "kick_difference_ms": None if difference is None else round(difference, 1),
        "kick_spread_out_ms": spreads["outgoing"], "kick_spread_in_ms": spreads["incoming"],
        "kicks_out": counts["outgoing"], "kicks_in": counts["incoming"],
        "correlation_lag_first_ms": lags[0][0], "correlation_first": round(lags[0][1], 3),
        "correlation_lag_second_ms": lags[1][0], "correlation_second": round(lags[1][1], 3),
        "verdict": verdict,
    }

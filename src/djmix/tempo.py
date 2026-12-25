"""Tempo folding and the tempo-gap check.

Two jobs, both small and self-contained:

- fold_tempo() moves a tempo into the project's 120-128 BPM band by halving or
  doubling it. Beat trackers often report a house track at half or double speed
  (63 or 252 instead of 126), and those are the same music at a different count.

- tempo_gap_check() refuses a pair whose tempos are too far apart to be matched by
  one constant time-stretch without sounding wrong.

Both read their limits from config, so there is one place to change them.
(At step 5 those limits move again, into rules.yaml.)
"""
from djmix import config


def fold_tempo(bpm, bpm_min=None, bpm_max=None):
    """Halve or double a tempo until it lands in the [bpm_min, bpm_max] band.

    Returns (folded_bpm, factor), where factor is what the original was multiplied
    by: 1.0 (unchanged), 2.0 (it was half speed), 0.5 (it was double speed), and so
    on for further halvings or doublings.

    Raises ValueError when no number of halvings or doublings lands in the band.
    100 BPM is the clear example: it folds to 50, 100, 200, 400 ... and none of
    those is between 120 and 128, so the track does not belong in this project.
    """
    bpm_min = config.BPM_MIN if bpm_min is None else bpm_min
    bpm_max = config.BPM_MAX if bpm_max is None else bpm_max
    bpm = float(bpm)

    if bpm <= 0:
        raise ValueError(f"Tempo must be positive, got {bpm}.")
    if bpm_min <= 0 or bpm_max <= bpm_min:
        raise ValueError(f"Bad tempo band: {bpm_min}-{bpm_max}.")

    # Try a sensible range of powers of two in both directions.
    for power in range(-6, 7):
        factor = 2.0 ** power
        candidate = bpm * factor
        if bpm_min <= candidate <= bpm_max:
            return candidate, factor

    raise ValueError(
        f"{bpm:.2f} BPM cannot be folded into {bpm_min:.0f}-{bpm_max:.0f} BPM by "
        f"halving or doubling (it gives {_fold_options(bpm, bpm_min, bpm_max)}). "
        "This track is outside the project's tempo range."
    )


def _fold_options(bpm, bpm_min, bpm_max):
    """Show the nearest halvings/doublings, to make the error message useful."""
    options = []
    for power in range(-3, 4):
        value = bpm * (2.0 ** power)
        if 0.25 * bpm_min <= value <= 4 * bpm_max:
            options.append(f"{value:.1f}")
    return ", ".join(options)


def refine_tempo_from_downbeats(downbeats, start_index, bars, beats_per_bar=4):
    """Measure tempo precisely by fitting a straight line through a run of downbeats.

    WHY THIS EXISTS. analyze.beats.tempo_bpm() takes the median of 8-beat spans. Beat This
    writes times on a 20 ms grid, so that median can only land on certain values and the
    tempo comes out quantised to roughly +/-0.35 BPM. That is fine for QA ("is this track
    about 128?") but far too coarse to build a time-stretch ratio from: a 0.5% error in the
    ratio puts the two tracks 179 ms apart by the end of a 16-bar transition, which is a
    third of a beat and sounds like a train wreck.

    Fitting a line through many downbeats averages the grid noise away. Each downbeat is
    about +/-10 ms off, but the SLOPE of a line through 25 of them is far more precise than
    any single one of them.

    IMPORTANT: this only works on a run of REGULAR bars. Fitted over a whole track it is
    useless, because a missing or extra downbeat shifts every later index and wrecks the
    line (t04 gives a residual std of 2536 ms that way). It must be given a window that
    find_stable_downbeat() has already checked.

    Returns a dict: bar_seconds, bpm, residual_std_ms, n_downbeats,
    window_start_s, window_end_s.
    """
    import numpy as np

    downbeats = np.asarray(downbeats, dtype=float)
    window = downbeats[start_index:start_index + bars + 1]
    if len(window) < 3:
        raise ValueError(
            f"Need at least 3 downbeats to fit a tempo, got {len(window)} "
            f"(asked for {bars} bars from index {start_index})."
        )

    steps = np.arange(len(window), dtype=float)
    slope, intercept = np.polyfit(steps, window, 1)  # seconds per bar
    if slope <= 0:
        raise ValueError(f"Fitted bar length is {slope:.4f}s, which is not a real tempo.")

    residuals = window - (slope * steps + intercept)
    return {
        "bar_seconds": float(slope),
        "bpm": float(60.0 * beats_per_bar / slope),
        "residual_std_ms": float(np.std(residuals) * 1000.0),
        "residual_max_ms": float(np.max(np.abs(residuals)) * 1000.0),
        "n_downbeats": int(len(window)),
        "window_start_s": float(window[0]),
        "window_end_s": float(window[-1]),
        "method": "local_least_squares_fit",
    }


def tempo_gap_pct(outgoing_bpm, incoming_bpm):
    """Percentage difference between two tempos, measured against the outgoing one.

    The outgoing track is the reference because it is the one that keeps its speed:
    only the incoming track is time-stretched (project constraint).
    """
    return 100.0 * abs(float(incoming_bpm) - float(outgoing_bpm)) / float(outgoing_bpm)


def stretch_ratio(outgoing_bpm, incoming_bpm):
    """How much the INCOMING track must be sped up or slowed down to match.

    Returns outgoing_bpm / incoming_bpm:
      > 1.0 means the incoming track must play faster,
      < 1.0 means slower,
      = 1.0 means the tempos already match.
    Only the incoming track is ever stretched, by this one constant ratio.
    """
    return float(outgoing_bpm) / float(incoming_bpm)


def tempo_gap_check(outgoing_bpm, incoming_bpm, outgoing_id="outgoing",
                    incoming_id="incoming", max_gap_pct=None):
    """Check two tempos are close enough to mix. Returns a dict; never raises.

    Keys: ok (bool), gap_pct, stretch_ratio, error (None or a plain-language message).

    The error message names BOTH tempos and says which track to change, because when
    this fails the useful question is "which track do I swap out?".
    """
    max_gap_pct = config.MAX_TEMPO_GAP_PCT if max_gap_pct is None else max_gap_pct
    gap = tempo_gap_pct(outgoing_bpm, incoming_bpm)
    ratio = stretch_ratio(outgoing_bpm, incoming_bpm)

    result = {
        "ok": gap <= max_gap_pct,
        "gap_pct": gap,
        "stretch_ratio": ratio,
        "outgoing_bpm": float(outgoing_bpm),
        "incoming_bpm": float(incoming_bpm),
        "error": None,
    }
    if not result["ok"]:
        direction = "faster" if ratio > 1.0 else "slower"
        result["error"] = (
            f"Tempo gap {gap:.2f}% between {outgoing_id} ({outgoing_bpm:.2f} BPM) and "
            f"{incoming_id} ({incoming_bpm:.2f} BPM) is above the {max_gap_pct:.0f}% limit. "
            f"Matching them would mean playing {incoming_id} {abs(1 - ratio) * 100:.2f}% "
            f"{direction}, which is too much for one constant stretch. "
            f"Change {incoming_id}: pick a track within "
            f"{outgoing_bpm * (1 - max_gap_pct / 100):.1f}-"
            f"{outgoing_bpm * (1 + max_gap_pct / 100):.1f} BPM."
        )
    return result


def bar_seconds(bpm, beats_per_bar=4):
    """Length of one bar in seconds at this tempo."""
    return 60.0 * beats_per_bar / float(bpm)


def bars_to_seconds(bars, bpm, beats_per_bar=4):
    """Length of `bars` bars in seconds at this tempo."""
    return float(bars) * bar_seconds(bpm, beats_per_bar)

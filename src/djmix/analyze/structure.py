"""Structure as fixed 16-bar blocks.

msaf was dropped: outputs/qa/msaf_qa.csv shows its boundaries land on the 16-bar grid no
better than chance (0.0 to 0.222 against a 0.1875 baseline, 6 rows). So instead of trying
to detect where sections change, this assumes what house and EDM almost always do: phrases
of 16 bars, starting from the first downbeat.

That is a real limitation, not a detector. It will be right about phrase LENGTH on a
typical 4/4 house track and wrong about where any particular section actually begins. It
is written down as a limitation rather than dressed up as segmentation.
"""
from djmix import config

BARS_PER_BLOCK = 16


def fixed_16bar_blocks(downbeats, bars_per_block=BARS_PER_BLOCK, start_s=None, end_s=None):
    """Split a downbeat grid into fixed blocks. Returns a list of dicts.

    Each block: index, start_bar, end_bar, start_s, end_s, complete.
    "complete" is False for a final block that ran out of downbeats, so a half block at
    the end of a track is never mistaken for a real 16-bar phrase.
    """
    if bars_per_block < 1:
        raise ValueError(f"bars_per_block must be at least 1, got {bars_per_block}.")

    downbeats = [float(t) for t in downbeats]
    if start_s is not None:
        downbeats = [t for t in downbeats if t >= start_s - 1e-6]
    if end_s is not None:
        downbeats = [t for t in downbeats if t <= end_s + 1e-6]
    if len(downbeats) < 2:
        return []

    blocks = []
    for block_index, first in enumerate(range(0, len(downbeats) - 1, bars_per_block)):
        last = min(first + bars_per_block, len(downbeats) - 1)
        blocks.append({
            "index": block_index,
            "start_bar": first,
            "end_bar": last,
            "start_s": round(downbeats[first], 3),
            "end_s": round(downbeats[last], 3),
            "n_bars": last - first,
            "complete": bool(last - first == bars_per_block),
        })
    return blocks


def block_for_bar(blocks, bar_index):
    """Which block a bar falls in, or None."""
    for block in blocks:
        if block["start_bar"] <= bar_index < block["end_bar"]:
            return block["index"]
    return None


# ---------------------------------------------------------------- detected boundaries

def detect_boundaries(spans, energy_dbfs, bass_active, snap_bars=None,
                      energy_jump_db=None):
    """Find where the music probably changes section, from energy and the bassline.

    This is deliberately crude, and it is NOT a replacement for the fixed blocks above:
    both are reported, and the fixed 16-bar grid remains the fallback.

    Two things mark a section change in house and EDM:
      - the full-mix energy jumps or drops sharply (a breakdown starting or the drop
        landing),
      - the bassline starts or stops (the single clearest arrangement change there is).

    A candidate bar is then SNAPPED to the nearest multiple of snap_bars. The reason is
    that these tracks are built on 8- and 16-bar phrases, so a boundary detected one or
    two bars late almost certainly belongs on the phrase line. Snapping also collapses
    several nearby candidates into one.

    spans:        (bar_index, start_s, end_s) per bar, from energy.bar_spans()
    energy_dbfs:  one level per bar, from energy.levels_per_bar()
    bass_active:  one True/False per bar, from energy.bass_activity()

    Returns a list of dicts: bar, start_s, reason, energy_change_db.
    """
    snap_bars = config.SECTION_SNAP_BARS if snap_bars is None else snap_bars
    energy_jump_db = (config.SECTION_ENERGY_JUMP_DB if energy_jump_db is None
                      else energy_jump_db)
    if snap_bars < 1:
        raise ValueError(f"snap_bars must be at least 1, got {snap_bars}.")
    if len(spans) != len(energy_dbfs) or len(spans) != len(bass_active):
        raise ValueError(
            f"spans ({len(spans)}), energy ({len(energy_dbfs)}) and bass_active "
            f"({len(bass_active)}) must be the same length.")
    if len(spans) < 2:
        return []

    first_bar = spans[0][0]
    candidates = {}
    for i in range(1, len(spans)):
        change = float(energy_dbfs[i]) - float(energy_dbfs[i - 1])
        energy_marked = abs(change) >= energy_jump_db
        bass_marked = bool(bass_active[i]) != bool(bass_active[i - 1])
        if not (energy_marked or bass_marked):
            continue

        if energy_marked and bass_marked:
            # Sorted, so this label is always identical to the one _merge_reasons builds.
            # Without that, the same cause was reported as both "bass+energy" and
            # "energy+bass" depending on how the candidates happened to collapse.
            reason = "bass+energy"
        elif bass_marked:
            reason = "bass"
        else:
            reason = "energy"

        # Snap to the phrase grid, measured from the first bar analysed.
        offset = spans[i][0] - first_bar
        snapped_offset = int(round(offset / snap_bars)) * snap_bars
        snapped_bar = first_bar + snapped_offset
        if snapped_bar < first_bar or snapped_bar > spans[-1][0]:
            continue

        # If two candidates snap to the same bar, keep the one with the bigger evidence.
        existing = candidates.get(snapped_bar)
        if existing is None or abs(change) > abs(existing["energy_change_db"]):
            start_s = next((s for b, s, _ in spans if b == snapped_bar), None)
            candidates[snapped_bar] = {
                "bar": snapped_bar,
                "start_s": None if start_s is None else round(start_s, 3),
                "reason": reason if existing is None else _merge_reasons(
                    existing["reason"], reason),
                "energy_change_db": round(change, 1),
            }
        elif existing is not None:
            existing["reason"] = _merge_reasons(existing["reason"], reason)

    return [candidates[bar] for bar in sorted(candidates)]


def _merge_reasons(first, second):
    """Combine two reasons for the same snapped bar."""
    parts = set(first.split("+")) | set(second.split("+"))
    return "+".join(sorted(parts))

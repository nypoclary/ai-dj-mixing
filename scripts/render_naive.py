"""Render a naive comparison mix for each plan, to listen against the baseline.

The naive version is what a plain crossfade sounds like:
  - FULL MIXES, not stems. No per-stem control at all.
  - An equal-gain linear crossfade across the same 16 bars.
  - NO loudness matching: both tracks play at their own level.
  - Same cue points and the SAME time-stretch as the baseline.

The stretch is kept on purpose. Without it the naive mix would fail on tempo, and the
comparison would only prove that beatmatching works. Holding tempo constant isolates the
two things actually being tested: stem-based envelopes, and LUFS level matching.

    python scripts/render_naive.py --all
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from djmix import config
from djmix.audio_io import load_wav, save_wav
from djmix.plan import load_plan, required_span
from djmix.render import stretch

PLANS_DIR = config.ROOT / "plans" / "baseline"


def render_naive(plan, out_path, sample_rate=None):
    """Render the naive equal-gain crossfade. Returns a dict like render_plan does."""
    sample_rate = config.SAMPLE_RATE if sample_rate is None else sample_rate
    transition = plan["transition"]
    length_bars = transition["length_bars"]
    lead_in_bars = transition["lead_in_bars"]
    lead_out_bars = transition["lead_out_bars"]
    bar_seconds = transition["bar_seconds"]
    ratio = plan["incoming"]["time_stretch_ratio"]

    total_bars = lead_in_bars + length_bars + lead_out_bars
    total_samples = int(round(total_bars * bar_seconds * sample_rate))
    transition_start = int(round(lead_in_bars * bar_seconds * sample_rate))
    transition_samples = int(round(length_bars * bar_seconds * sample_rate))

    mix = np.zeros((total_samples, config.CHANNELS), dtype=np.float32)

    # Outgoing: full mix, full gain through the lead-in, then fading out linearly.
    start_s, end_s = required_span(plan, "outgoing")
    outgoing, _ = load_wav(config.ROOT / plan["outgoing"]["wav"], start_s, end_s)
    gains = np.ones(len(outgoing), dtype=np.float32)
    fade_end = min(len(outgoing), transition_start + transition_samples)
    if fade_end > transition_start:
        gains[transition_start:fade_end] = np.linspace(
            1.0, 0.0, fade_end - transition_start, dtype=np.float32)
    gains[fade_end:] = 0.0
    take = min(len(outgoing), total_samples)
    mix[:take] += outgoing[:take] * gains[:take, None]

    # Incoming: full mix, stretched, fading in linearly across the same bars.
    start_s, end_s = required_span(plan, "incoming")
    incoming, _ = load_wav(config.ROOT / plan["incoming"]["wav"], start_s, end_s)
    incoming = stretch(incoming, sample_rate, ratio)
    gains = np.ones(len(incoming), dtype=np.float32)
    fade = min(len(incoming), transition_samples)
    gains[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    room = total_samples - transition_start
    take = min(len(incoming), room)
    mix[transition_start:transition_start + take] += incoming[:take] * gains[:take, None]

    # Same final normalisation as the baseline, so the comparison is about the mix and
    # not about one file simply being louder than the other.
    peak_before = float(np.max(np.abs(mix))) if mix.size else 0.0
    target = 10.0 ** (config.OUTPUT_PEAK_DBFS / 20.0)
    normalise_gain = target / peak_before if peak_before > 0 else 1.0
    mix = mix * normalise_gain

    save_wav(out_path, mix, sample_rate, subtype="PCM_16")
    return {
        "pair": plan.get("pair"),
        "duration_s": round(total_samples / sample_rate, 3),
        "peak_before_normalise": round(peak_before, 4),
        "normalise_gain": round(normalise_gain, 6),
        "normalise_gain_db": round(20.0 * np.log10(normalise_gain), 2),
        "peak_after_normalise_dbfs": round(20.0 * np.log10(float(np.max(np.abs(mix)))), 3),
        "out_path": str(out_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true")
    group.add_argument("--plan")
    args = parser.parse_args()

    paths = sorted(PLANS_DIR.glob("*.json")) if args.all else [Path(args.plan)]
    config.MIXES_DIR.mkdir(parents=True, exist_ok=True)

    for path in paths:
        plan = load_plan(path)
        out_path = config.MIXES_DIR / f"{plan['pair']}_naive.wav"
        result = render_naive(plan, out_path)
        print(f"{plan['pair']}: {result['duration_s']:.2f}s  "
              f"peak before {result['peak_before_normalise']:.4f} -> "
              f"gain {result['normalise_gain']:.6f} ({result['normalise_gain_db']:+.2f} dB) -> "
              f"{result['peak_after_normalise_dbfs']:.3f} dBFS")
        print(f"  wrote {out_path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()

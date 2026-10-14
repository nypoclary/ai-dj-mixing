"""Project paths and constants (folders, sample rate, BPM limits, output peak)."""
from pathlib import Path

# Project folders
ROOT = Path(__file__).resolve().parents[2]
TRACKS_DIR = ROOT / "data" / "tracks"  # original files (read-only)
TRACKS_WAV_DIR = ROOT / "data" / "tracks_wav"  # converted 44.1 kHz stereo WAVs (pipeline input)
TRACKS_CSV = ROOT / "data" / "tracks.csv"
CACHE_DIR = ROOT / "data" / "cache"
FEATURES_DIR = CACHE_DIR / "features"
CHECKS_DIR = ROOT / "outputs" / "checks"
QA_DIR = ROOT / "outputs" / "qa"

# Audio format for converted tracks
SAMPLE_RATE = 44100
CHANNELS = 2

# Beat tracking
# "beat_this" (default) or "librosa" (fallback, no neural network).
BEAT_BACKEND = "beat_this"
# Beat This model: "final0" (~78 MB, best) or "small0" (~8 MB, faster on CPU).
BEAT_THIS_CHECKPOINT = "final0"

# Output
OUTPUT_PEAK_DBFS = -1.0

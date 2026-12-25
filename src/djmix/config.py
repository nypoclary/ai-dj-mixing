"""Project paths and constants (folders, sample rate, BPM limits, output peak)."""
from pathlib import Path

# Project folders
ROOT = Path(__file__).resolve().parents[2]
TRACKS_DIR = ROOT / "data" / "tracks"  # original files (read-only)
TRACKS_WAV_DIR = ROOT / "data" / "tracks_wav"  # converted 44.1 kHz stereo WAVs (pipeline input)
TRACKS_CSV = ROOT / "data" / "tracks.csv"
CACHE_DIR = ROOT / "data" / "cache"
FEATURES_DIR = CACHE_DIR / "features"
STEMS_DIR = CACHE_DIR / "stems"
CHECKS_DIR = ROOT / "outputs" / "checks"
QA_DIR = ROOT / "outputs" / "qa"
MIXES_DIR = ROOT / "outputs" / "mixes"

# Audio format for converted tracks
SAMPLE_RATE = 44100
CHANNELS = 2

# Beat tracking
# "beat_this" (default) or "librosa" (fallback, no neural network).
BEAT_BACKEND = "beat_this"
# Beat This model: "final0" (~78 MB, best) or "small0" (~8 MB, faster on CPU).
BEAT_THIS_CHECKPOINT = "final0"

# Stem separation
# Demucs model. htdemucs gives 4 stems in this order: drums, bass, other, vocals.
DEMUCS_MODEL = "htdemucs"
# Only the transition regions are separated, to save CPU time (deliberate v0 limitation):
# the last REGION_SECONDS of an outgoing track and the first REGION_SECONDS of an incoming one.
# If a track is short enough that its two regions overlap, the whole track is separated instead.
REGION_SECONDS = 120.0

# Track pairs for prototype v0, as (outgoing, incoming).
# t03 Strobe is excluded: its intro and outro downbeats are unreliable (see PROJECT_LOG STAGE 5).
V0_PAIRS = [("t01", "t02"), ("t02", "t04"), ("t04", "t01")]

# Transition planning
# These come from rules.yaml, which is the SINGLE SOURCE OF TRUTH (prototype v0 step 5).
# They are read once here so the rest of the code can use plain constants, but the only
# place to CHANGE them is rules.yaml.
RULES_FILE = ROOT / "rules.yaml"


def load_rules(path=None):
    """Read rules.yaml and return its `rules` section as a dict."""
    import yaml

    path = RULES_FILE if path is None else path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "rules" not in data:
        raise ValueError(f"{path} has no 'rules' section.")
    return data["rules"]


RULES = load_rules()

BPM_MIN = float(RULES["bpm_min"])  # project constraint: 4/4 house/EDM, 120-128 BPM
BPM_MAX = float(RULES["bpm_max"])
# Measurement tolerance on that band. The nominal band above is what the project claims;
# these are the bounds a measured tempo is actually judged against. See rules.yaml.
BPM_BAND_TOLERANCE = float(RULES["bpm_band_tolerance"])
BPM_MIN_ACCEPTED = BPM_MIN - BPM_BAND_TOLERANCE
BPM_MAX_ACCEPTED = BPM_MAX + BPM_BAND_TOLERANCE
MAX_TEMPO_GAP_PCT = float(RULES["max_tempo_gap_pct"])
ALLOWED_LENGTHS_BARS = tuple(RULES["allowed_lengths_bars"])
DEFAULT_LENGTH_BARS = int(RULES["default_length_bars"])
LEAD_IN_BARS = 8  # bars of the outgoing track before the transition starts
LEAD_OUT_BARS = 8  # bars of the incoming track after the transition ends
# 8 + 16 + 8 = 32 bars, which is about 60 s at 128 BPM: the "~1 minute excerpt".

# A downbeat is "stable" if every bar in the span that follows it is within this
# fraction of the median bar length. This is what stops the baseline from starting
# on t01's ragged intro, where one bar gap is 6.62 s against a median of 1.88 s.
STABLE_BAR_TOLERANCE = 0.10  # 10%

# Rendering
# A gain envelope can step instantly (the bass swap). Applied literally that is a jump in
# the waveform and clicks, so the renderer ramps across this many milliseconds instead.
# 5 ms is long enough to remove the click and short enough to still sound instant:
# one beat at 128 BPM is 469 ms, so this is about 1% of a beat.
RAMP_MS = 5.0

# pedalboard.time_stretch quality setting.
# high_quality=True (pedalboard's default) uses the R3 engine, which was MEASURED here to
# stretch about 0.12% further than asked: roughly 36 ms of drift over a 16-bar transition.
# high_quality=False (R2) measured 0.003%. At the ~1.5% stretches this project uses, the
# audible quality difference is negligible, so timing accuracy wins.
# See PROJECT_LOG STAGE 11. Do not change without re-running the alignment check.
TIME_STRETCH_HIGH_QUALITY = False

# Beat alignment between the two tracks during the transition, in milliseconds.
# Below WARN the two kicks fuse into one sound; between WARN and FAIL they are heard as a
# flam or doubled kick; above FAIL they are clearly two separate hits.
ALIGNMENT_WARN_MS = 10.0
ALIGNMENT_FAIL_MS = 25.0
# Predicted and measured drift are two different methods. When they disagree by more than
# this, neither is trusted and the pair is flagged for a listening check instead.
ALIGNMENT_DISAGREE_MS = 10.0

# Per-bar activity thresholds (step 4). A stem is "active" in a bar when its RMS level
# is above these. Set from the measured stems: t04's vocal hook sits well above -40 dBFS
# while its instrumental stretches sit well below.
VOCAL_ACTIVE_DBFS = -40.0
BASS_ACTIVE_DBFS = -40.0

# LLM planner (step 6)
# The model is read from .env as OPENAI_MODEL; this is the fallback default.
LLM_MODEL = "gpt-5.6-luna"
# A reasoning model. "low" keeps a call well inside the timeout below.
LLM_REASONING_EFFORT = "low"
LLM_TIMEOUT_S = 30.0
LLM_MAX_ATTEMPTS = 3
# Hand-entered prices, USD per million tokens, used only for the ESTIMATE in the log.
# The real figure is whatever OpenAI bills.
LLM_PRICES_USD_PER_MTOK = {
    "gpt-5.6-luna": {"input": 1.25, "output": 10.0},
}

# Section boundary detection (step 4). A bar starts a new section when the full-mix
# energy jumps by at least this much, or when the bassline starts or stops. Candidates are
# then snapped to an 8-bar grid, because house and EDM change on 8- and 16-bar phrases.
SECTION_ENERGY_JUMP_DB = 3.0
SECTION_SNAP_BARS = 8

# Output
OUTPUT_PEAK_DBFS = float(RULES["output_peak_dbfs"])

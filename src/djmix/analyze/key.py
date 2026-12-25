"""Musical key from chroma, using the Krumhansl-Schmuckler profiles.

How it works, in plain language:
1. Chroma says how much of each of the 12 pitch classes (C, C#, D, ...) is present,
   averaged over the whole span. A track in A minor has a lot of A, C and E.
2. Krumhansl and Kessler measured, by experiment, how strongly listeners feel each of the
   12 pitch classes "belongs" in a major key and in a minor key. Those two 12-number
   patterns are the profiles below.
3. Rotating a profile to each of the 12 possible tonics gives 24 candidate keys
   (12 major + 12 minor). The key whose profile best matches the measured chroma wins.
   "Best match" is the Pearson correlation between the two 12-number lists.

Confidence here is the GAP between the winner and the runner-up, not the winner's own
correlation. A track can match C major at 0.85 and A minor at 0.84: a high score, but the
answer is nearly a coin toss between a key and its relative minor. The gap says that.

Keys are also reported as Camelot codes, the notation DJs use, because the clash score
below is defined on the Camelot wheel.
"""
import numpy as np

# Krumhansl-Kessler probe-tone profiles, starting at the tonic.
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Camelot wheel: the hour number for each tonic, for major (B) and minor (A) keys.
# 8B is C major and 8A is A minor; going up a fifth moves one hour clockwise.
CAMELOT_MAJOR_HOUR = {"C": 8, "G": 9, "D": 10, "A": 11, "E": 12, "B": 1,
                      "F#": 2, "C#": 3, "G#": 4, "D#": 5, "A#": 6, "F": 7}
CAMELOT_MINOR_HOUR = {"A": 8, "E": 9, "B": 10, "F#": 11, "C#": 12, "G#": 1,
                      "D#": 2, "A#": 3, "F": 4, "C": 5, "G": 6, "D": 7}


def camelot_code(tonic, mode):
    """Return the Camelot code for a key, e.g. ("C", "major") -> "8B"."""
    if mode == "major":
        return f"{CAMELOT_MAJOR_HOUR[tonic]}B"
    return f"{CAMELOT_MINOR_HOUR[tonic]}A"


def parse_camelot(code):
    """Split a Camelot code into (hour, letter), e.g. "8B" -> (8, "B")."""
    code = str(code).strip().upper()
    if len(code) < 2:
        raise ValueError(f'"{code}" is not a Camelot code (it is too short).')
    letter = code[-1]
    if letter not in ("A", "B"):
        raise ValueError(f'"{code}" is not a Camelot code (it must end in A or B).')
    try:
        hour = int(code[:-1])
    except ValueError:
        raise ValueError(f'"{code}" is not a Camelot code (the hour must be a number).')
    if not 1 <= hour <= 12:
        raise ValueError(f'"{code}" is not a Camelot code (the hour must be 1 to 12).')
    return hour, letter


def clash_score(code_a, code_b):
    """How badly two keys clash, on the Camelot wheel. 0 means they are the same.

    The formula, and why:

        clash = (how far apart the hours are, going the short way round)
              + (1 if one is major and the other minor, else 0)

    The hour distance is circular, so 12 and 1 are one hour apart, not eleven. It runs
    from 0 to 6, because the wheel has 12 hours and you can always go the short way.

    The DJ rule of thumb is that two tracks mix in key when they are at the SAME hour, or
    ONE hour apart with the same letter, or at the same hour with different letters (a
    relative major and minor, like 8A and 8B, which share all their notes). Every one of
    those comes out as 0 or 1 here, so "compatible" is simply "clash <= 1".

    Examples: 8A vs 8A = 0 (identical). 8A vs 8B = 0 + 1 = 1 (relative minor/major).
    8A vs 9A = 1 + 0 = 1 (one step round the wheel). 8A vs 2A = 6 + 0 = 6 (opposite
    side of the wheel: a semitone-clash in practice, the worst case).
    """
    hour_a, letter_a = parse_camelot(code_a)
    hour_b, letter_b = parse_camelot(code_b)
    difference = abs(hour_a - hour_b)
    hour_distance = min(difference, 12 - difference)  # the short way round
    mode_difference = 0 if letter_a == letter_b else 1
    return hour_distance + mode_difference


def keys_are_compatible(code_a, code_b, max_clash=1):
    """True when two keys are close enough on the wheel to mix."""
    return clash_score(code_a, code_b) <= max_clash


def estimate_key(audio_path, start_s=None, end_s=None, sample_rate=22050):
    """Estimate the key of one span of a track. Returns a dict.

    Keys: tonic, mode, name, camelot, correlation, runner_up, confidence, chroma.
    """
    import librosa

    from djmix.audio_io import load_wav

    samples, file_rate = load_wav(audio_path, start_s, end_s)
    mono = samples.mean(axis=1)
    # Key detection does not need full bandwidth, and 22.05 kHz is much faster.
    mono = librosa.resample(mono, orig_sr=file_rate, target_sr=sample_rate)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sample_rate)
    return key_from_chroma(chroma.mean(axis=1))


def key_from_chroma(chroma_mean):
    """Match a 12-number chroma vector against all 24 keys. Returns the same dict."""
    chroma_mean = np.asarray(chroma_mean, dtype=float)
    if chroma_mean.shape != (12,):
        raise ValueError(f"Chroma must have 12 numbers, got {chroma_mean.shape}.")
    if np.all(chroma_mean == chroma_mean[0]):
        raise ValueError("Chroma is flat: every pitch class is equal, so there is no key.")

    scores = []
    for tonic_index in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            rotated = np.roll(profile, tonic_index)
            correlation = float(np.corrcoef(chroma_mean, rotated)[0, 1])
            scores.append((correlation, PITCH_NAMES[tonic_index], mode))

    scores.sort(reverse=True)
    best_correlation, tonic, mode = scores[0]
    runner_up_correlation, runner_tonic, runner_mode = scores[1]

    return {
        "tonic": tonic,
        "mode": mode,
        "name": f"{tonic} {mode}",
        "camelot": camelot_code(tonic, mode),
        "correlation": round(best_correlation, 4),
        "runner_up": f"{runner_tonic} {runner_mode}",
        "runner_up_camelot": camelot_code(runner_tonic, runner_mode),
        "runner_up_correlation": round(runner_up_correlation, 4),
        # The GAP to the runner-up, not the winner's score: see the module docstring.
        "confidence": round(best_correlation - runner_up_correlation, 4),
        "chroma": [round(float(v), 5) for v in chroma_mean],
    }


def are_relatives(camelot_a, camelot_b):
    """True when two keys share a Camelot NUMBER: a relative major/minor pair.

    8A and 8B, for example. They contain exactly the same notes, so a chroma-based
    detector genuinely cannot tell them apart: the evidence it looks at is identical.
    Confusing these two is an ambiguity, not an error.
    """
    hour_a, letter_a = parse_camelot(camelot_a)
    hour_b, letter_b = parse_camelot(camelot_b)
    return hour_a == hour_b and letter_a != letter_b


def are_parallels(name_a, name_b):
    """True when two key NAMES share a tonic but differ in mode: E major and E minor.

    Not the same as relatives, and a much more serious mistake. A parallel pair differs
    in three of its seven notes, so the chroma really is different and the detector had
    the evidence it needed. On the Camelot wheel they are three hours and a mode apart,
    which is a clash score of 4 out of a possible 7.
    """
    parts_a, parts_b = str(name_a).split(), str(name_b).split()
    if len(parts_a) != 2 or len(parts_b) != 2:
        return False
    return parts_a[0] == parts_b[0] and parts_a[1] != parts_b[1]

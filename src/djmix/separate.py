"""Demucs wrapper: split a track into vocals, drums, bass and other stems, with caching.

One entry point: get_stems(). Everything else supports it.

Only the transition regions are separated, not whole tracks (deliberate v0 limitation,
see CLAUDE.md). A track that is outgoing in a pair needs its last REGION_SECONDS; a track
that is incoming needs its first REGION_SECONDS. In the v0 pair list every track is both,
so most tracks need two regions. If those two regions overlap, the track is short enough
that separating it whole is simpler and cheaper, and that is what happens.

Results are cached under data/cache/stems/<track_id>/<key>/ where <key> contains everything
that changes the output: the model, the wrapper version, a hash of the WAV's bytes, and the
region bounds. This is the same content-hash pattern as analyze/beats.py:cache_path. A cached
region is reused and never recomputed unless force=True.

Determinism: apply_model() defaults to shifts=1, which applies a RANDOM time shift and then
averages, so the same input gives slightly different stems each run. We pass shifts=0 so a
rerun reproduces the stems exactly. This is what makes "same plan gives the same output"
testable later in the renderer.
"""
import json
import time
from pathlib import Path

import numpy as np

from djmix import config
from djmix.analyze.beats import file_sha1, require_wav
from djmix.audio_io import load_wav, save_wav, wav_info

# Bump when the output of get_stems() changes, to invalidate old caches.
WRAPPER_VERSION = "1"

# The four stems htdemucs produces, in the order the model returns them.
# Checked at run time against model.sources, so a model change cannot silently reorder them.
STEM_NAMES = ("drums", "bass", "other", "vocals")

# Loaded once and reused: loading the model takes a few seconds.
_MODEL_CACHE = {}


def region_bounds(duration_s, role, region_seconds=None):
    """Return (start_s, end_s) of the region a track needs for one role.

    role "outgoing": the LAST region_seconds of the track (where we mix out of it).
    role "incoming": the FIRST region_seconds of the track (where we mix into it).

    A track shorter than region_seconds gives back the whole track.
    """
    region_seconds = config.REGION_SECONDS if region_seconds is None else region_seconds
    duration_s = float(duration_s)
    if role == "incoming":
        return 0.0, min(region_seconds, duration_s)
    if role == "outgoing":
        return max(0.0, duration_s - region_seconds), duration_s
    raise ValueError(f'Unknown role "{role}". Use "incoming" or "outgoing".')


def needed_regions(duration_s, roles, region_seconds=None):
    """Work out which regions of one track must be separated, given the roles it plays.

    roles: any iterable containing "incoming" and/or "outgoing".

    Returns a list of (name, start_s, end_s), where name is "head", "tail" or "full".

    The one interesting case: when a track plays both roles and its head and tail overlap,
    two separate regions would cover the same audio twice. The whole track is returned as a
    single "full" region instead, which is both cheaper and simpler for the renderer.
    """
    roles = set(roles)
    unknown = roles - {"incoming", "outgoing"}
    if unknown:
        raise ValueError(f"Unknown roles: {sorted(unknown)}. Use 'incoming' and/or 'outgoing'.")
    if not roles:
        raise ValueError("No roles given, so no region is needed.")

    duration_s = float(duration_s)
    head = region_bounds(duration_s, "incoming", region_seconds) if "incoming" in roles else None
    tail = region_bounds(duration_s, "outgoing", region_seconds) if "outgoing" in roles else None

    if head and tail:
        # Overlapping (or touching) regions -> one region covering the whole track.
        if head[1] >= tail[0]:
            return [("full", 0.0, duration_s)]
        return [("head", head[0], head[1]), ("tail", tail[0], tail[1])]
    if head:
        # Head alone covering the whole track is a "full" region, not a "head".
        name = "full" if head[1] >= duration_s else "head"
        return [(name, head[0], head[1])]
    name = "full" if tail[0] <= 0.0 else "tail"
    return [(name, tail[0], tail[1])]


def roles_from_pairs(pairs=None):
    """Return {track_id: set of roles} from a list of (outgoing, incoming) pairs.

    With the v0 pairs t01->t02, t02->t04, t04->t01 every track is both outgoing and
    incoming, because the three pairs form a cycle.
    """
    pairs = config.V0_PAIRS if pairs is None else pairs
    roles = {}
    for outgoing, incoming in pairs:
        roles.setdefault(outgoing, set()).add("outgoing")
        roles.setdefault(incoming, set()).add("incoming")
    return roles


def cache_dir(audio_path, track_id, region_name, start_s, end_s, model=None):
    """Return the cache folder for one separated region.

    The folder name holds everything that changes the result, so a different model, a
    different wrapper version, an edited audio file or a different region all get their
    own folder instead of silently reusing the wrong stems.
    """
    model = model or config.DEMUCS_MODEL
    track_id = track_id or Path(audio_path).stem
    content_hash = file_sha1(audio_path)[:12]
    name = (
        f"{model}_v{WRAPPER_VERSION}_{content_hash}_"
        f"{region_name}_{start_s:.1f}-{end_s:.1f}"
    )
    return config.STEMS_DIR / track_id / name


def get_stems(audio_path, track_id=None, region_name="full", start_s=None, end_s=None,
              model=None, force=False):
    """Separate one region of one track into 4 stems. Return the stage's JSON record.

    audio_path:  a converted .wav (see scripts/convert_to_wav.py).
    track_id:    cache folder name. None means the file name without its extension.
    region_name: "head", "tail" or "full" - a label only; the bounds below do the work.
    start_s/end_s: the region to separate. None means the start / the end of the file.
    force:       True re-separates even when a cached result exists.

    The returned dict is also written to meta.json next to the stems. It records the region
    START, which the renderer needs: plan times are in whole-track seconds, but a stem file
    begins at start_s, so the renderer subtracts it to find the right offset.
    """
    require_wav(audio_path)
    audio_path = Path(audio_path)
    track_id = track_id or audio_path.stem
    model = model or config.DEMUCS_MODEL

    duration, sample_rate, _ = wav_info(audio_path)
    start_s = 0.0 if start_s is None else max(0.0, float(start_s))
    end_s = duration if end_s is None else min(float(end_s), duration)

    folder = cache_dir(audio_path, track_id, region_name, start_s, end_s, model)
    meta_file = folder / "meta.json"

    # 1. Use the cached stems if the whole set is there.
    if not force and _cache_is_complete(folder):
        record = json.loads(meta_file.read_text())
        record["from_cache"] = True  # returned only, not stored in meta.json
        return record

    # 2. Otherwise separate the region.
    samples, sample_rate = load_wav(audio_path, start_s, end_s)
    started = time.time()
    stems = _run_demucs(samples, sample_rate, model)
    elapsed = time.time() - started

    # 3. Write the four stem WAVs and the JSON record.
    folder.mkdir(parents=True, exist_ok=True)
    stem_paths = {}
    for name, audio in stems.items():
        stem_paths[name] = str(save_wav(folder / f"{name}.wav", audio, sample_rate))

    record = {
        "track_id": track_id,
        "source_wav": str(audio_path),
        "content_sha1": file_sha1(audio_path)[:12],
        "model": model,
        "wrapper_version": WRAPPER_VERSION,
        "shifts": 0,
        "region": {
            "name": region_name,
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "duration_s": round(end_s - start_s, 3),
        },
        "sample_rate": int(sample_rate),
        "stems": stem_paths,
        "elapsed_seconds": round(elapsed, 1),
    }
    meta_file.write_text(json.dumps(record, indent=2))
    record["from_cache"] = False
    return record


def _cache_is_complete(folder):
    """True only if meta.json and all four stem WAVs exist.

    Checking every file means a run interrupted half way (Ctrl-C, flat battery) is redone
    rather than treated as finished.
    """
    if not (folder / "meta.json").exists():
        return False
    return all((folder / f"{name}.wav").exists() for name in STEM_NAMES)


def _load_model(model_name):
    """Load a Demucs model once and keep it in memory for later calls."""
    if model_name not in _MODEL_CACHE:
        from demucs.pretrained import get_model

        model = get_model(model_name)
        model.cpu()
        model.eval()
        _MODEL_CACHE[model_name] = model
    return _MODEL_CACHE[model_name]


def _run_demucs(samples, sample_rate, model_name):
    """Run Demucs on one region of audio. Return {stem name: array (frames, channels)}.

    samples: float32 array (frames, channels) as load_wav returns it.

    Three details that matter:
    - Demucs wants (channels, frames), the transpose of our layout, so we swap on the way
      in and back again on the way out.
    - The input is standardised (mean 0, standard deviation 1) before the model and undone
      afterwards. This is what Demucs' own separate.py does; skipping it gives stems at the
      wrong level.
    - shifts=0 keeps the run reproducible (see the module docstring).
    """
    import torch
    from demucs.apply import apply_model

    model = _load_model(model_name)

    if sample_rate != model.samplerate:
        raise ValueError(
            f"{model_name} expects {model.samplerate} Hz but the audio is {sample_rate} Hz. "
            "Convert with scripts/convert_to_wav.py."
        )
    if tuple(model.sources) != STEM_NAMES:
        raise ValueError(
            f"{model_name} returned stems {tuple(model.sources)} but this wrapper expects "
            f"{STEM_NAMES}. Update STEM_NAMES before using this model."
        )

    mix = torch.from_numpy(np.ascontiguousarray(samples.T))  # (channels, frames)
    if mix.shape[0] != model.audio_channels:
        raise ValueError(
            f"{model_name} expects {model.audio_channels} channels but the audio has "
            f"{mix.shape[0]}."
        )

    # Standardise using the mono mixdown, exactly as Demucs' own separate.py does.
    reference = mix.mean(0)
    mean, std = reference.mean(), reference.std()
    mix = (mix - mean) / std

    with torch.no_grad():
        sources = apply_model(
            model, mix[None], device="cpu",
            shifts=0,        # no random shift: reproducible
            split=True,      # process in chunks so memory stays reasonable
            overlap=0.25,
            progress=False,
        )[0]

    sources = sources * std + mean  # undo the standardisation
    return {
        name: sources[i].numpy().T.astype(np.float32)  # back to (frames, channels)
        for i, name in enumerate(model.sources)
    }

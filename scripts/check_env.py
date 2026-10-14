"""Check that Python and all required libraries import, and print their versions.

Run from the project root with the virtual environment active:
    python scripts/check_env.py

Prints a PASS/FAIL table. Exits with code 1 if any REQUIRED check fails,
so it can also be used in scripts or CI.
"""
import importlib
import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path

# Make the djmix package in src/ importable, to read the Beat This model name from config.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# (pip package name shown in the table, module to import, required?)
LIBRARIES = [
    ("numpy", "numpy", True),
    ("scipy", "scipy", True),
    ("soundfile", "soundfile", True),
    ("librosa", "librosa", True),
    ("torch", "torch", True),
    ("torchaudio", "torchaudio", True),
    ("demucs", "demucs", True),
    ("beat-this", "beat_this", True),
    ("msaf", "msaf", True),
    ("pedalboard", "pedalboard", True),
    ("pyyaml", "yaml", True),
    ("pytest", "pytest", True),
]

# (command name, required?, why it is needed)
COMMANDS = [
    ("ffmpeg", True, "convert M4A etc. to WAV; librosa decoding fallback"),
    ("rubberband", False, "not needed: pedalboard.time_stretch is used instead"),
]

EXPECTED_PYTHON = (3, 11)


def check_python():
    """Return (status, detail) for the Python version."""
    version = platform.python_version()
    if sys.version_info[:2] == EXPECTED_PYTHON:
        return "PASS", version
    return "FAIL", f"{version} (expected {EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]})"


def check_library(package_name, module_name):
    """Try to import a library. Return (status, version or error message)."""
    try:
        module = importlib.import_module(module_name)
    except Exception as error:  # any import problem counts as a failure
        return "FAIL", f"{type(error).__name__}: {error}"
    # Some libraries (e.g. beat_this) have no __version__, so ask pip's metadata instead.
    version = getattr(module, "__version__", None) or importlib.metadata.version(package_name)
    return "PASS", version


def check_beat_this_model():
    """Check the Beat This model is cached; if not, download it once (needs internet)."""
    try:
        import torch
        from beat_this.inference import load_checkpoint
        from djmix import config
    except Exception as error:
        return "FAIL", f"{type(error).__name__}: {error}"

    name = config.BEAT_THIS_CHECKPOINT
    path = Path(torch.hub.get_dir()) / "checkpoints" / f"beat_this-{name}.ckpt"
    if path.exists():
        return "PASS", f"{name} cached at {path}"
    try:
        load_checkpoint(name)  # downloads to the path above
    except Exception as error:
        return "FAIL", f"{name} not cached and download failed: {error}"
    return "PASS", f"{name} downloaded now to {path}"


def check_torch_device():
    """Return the best available torch device: 'cuda', 'mps' or 'cpu'."""
    try:
        import torch
    except Exception:
        return "FAIL", "torch not importable"
    if torch.cuda.is_available():
        return "PASS", "cuda (" + torch.cuda.get_device_name(0) + ")"
    if torch.backends.mps.is_available():
        return "PASS", "mps"
    return "PASS", "cpu"


def check_time_stretch():
    """pedalboard.time_stretch is our time-stretcher, so check it exists."""
    try:
        import pedalboard
    except Exception:
        return "FAIL", "pedalboard not importable"
    if hasattr(pedalboard, "time_stretch"):
        return "PASS", "pedalboard.time_stretch available"
    return "FAIL", "pedalboard.time_stretch missing (upgrade pedalboard)"


def check_command(command):
    """Return (found?, path) for a command-line program on the PATH."""
    path = shutil.which(command)
    return path is not None, path or "not found on PATH"


def main():
    rows = []  # each row: (check name, status, detail)

    rows.append(("python", *check_python()))
    for name, module_name, required in LIBRARIES:
        status, detail = check_library(name, module_name)
        if status == "FAIL" and not required:
            status = "WARN"
        rows.append((name, status, detail))
    rows.append(("torch device", *check_torch_device()))
    rows.append(("time stretch", *check_time_stretch()))
    rows.append(("beat-this model", *check_beat_this_model()))
    for command, required, reason in COMMANDS:
        found, path = check_command(command)
        if found:
            status = "PASS"
        elif required:
            status = "FAIL"
        else:
            status = "WARN"
        rows.append((f"{command} (cmd)", status, f"{path} [{reason}]"))

    # Print the table.
    print(f"\n{'CHECK':<16} {'STATUS':<7} DETAIL")
    print("-" * 70)
    for name, status, detail in rows:
        print(f"{name:<16} {status:<7} {detail}")
    print("-" * 70)

    failures = [name for name, status, _ in rows if status == "FAIL"]
    if failures:
        print(f"RESULT: FAIL ({len(failures)} required check(s) failed: {', '.join(failures)})")
        sys.exit(1)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()

"""Convert audio files (mp3, m4a, flac, ogg, wav) to 44.1 kHz stereo WAV with ffmpeg.

The pipeline (Beat This, Demucs, renderer) only reads these converted WAVs,
never the original MP3/M4A files. Originals are only read, never changed.

Usage (from the project root, with the venv active):
    python scripts/convert_to_wav.py                  # data/tracks -> data/tracks_wav
    python scripts/convert_to_wav.py some/other/folder
    python scripts/convert_to_wav.py --force          # re-convert files that already exist
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from djmix import config  # noqa: E402

AUDIO_EXTENSIONS = {".mp3", ".m4a", ".flac", ".ogg", ".wav"}


def convert_file(in_path, out_path):
    """Run ffmpeg: any input -> 16-bit PCM WAV at config.SAMPLE_RATE, config.CHANNELS channels."""
    command = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-i", str(in_path),
        "-ar", str(config.SAMPLE_RATE),
        "-ac", str(config.CHANNELS),
        "-c:a", "pcm_s16le",
        str(out_path),
    ]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("in_dir", nargs="?", default=str(config.TRACKS_DIR))
    parser.add_argument("--out-dir", default=str(config.TRACKS_WAV_DIR))
    parser.add_argument("--force", action="store_true", help="re-convert even if the WAV exists")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH. Install it first (see README).")

    in_dir, out_dir = Path(args.in_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in AUDIO_EXTENSIONS)
    if not files:
        print(f"No audio files found in {in_dir}")
        return

    used_names = set()
    for in_path in files:
        out_path = out_dir / (in_path.stem + ".wav")
        if out_path.name in used_names:
            print(f"SKIP  {in_path.name}: another file already converts to {out_path.name}")
            continue
        used_names.add(out_path.name)

        if out_path.exists() and not args.force:
            print(f"SKIP  {in_path.name}: {out_path} already exists")
            continue
        convert_file(in_path, out_path)
        print(f"DONE  {in_path.name} -> {out_path}")


if __name__ == "__main__":
    main()

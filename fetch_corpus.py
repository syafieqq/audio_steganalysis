#!/usr/bin/env python3
"""Turn a downloaded audio corpus into the WAV form the pipeline expects.

The paper uses INRIA Holidays for training and UCID for testing.  The audio
equivalents are ordinary public speech and sound corpora; this script takes any
directory of audio files, decodes them with ffmpeg, and writes fixed-length
16-bit mono WAVs at the configured sample rate.

    # LibriSpeech dev-clean (337 MB, 16 kHz mono speech - the closest match)
    curl -LO https://www.openslr.org/resources/12/dev-clean.tar.gz
    tar xf dev-clean.tar.gz
    python fetch_corpus.py LibriSpeech/dev-clean --out corpora/librispeech -n 300

    # ESC-50 (environmental sound, 44.1 kHz - gets resampled)
    python fetch_corpus.py ESC-50-master/audio --out corpora/esc50 -n 300

One clip is taken per source file, so the clips stay acoustically independent -
several clips cut from one recording would leak across a train/test split the
same way a cover and its own stego would.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from audiostego import Config
from audiostego.dataset import write_wav

AUDIO_SUFFIXES = {".flac", ".wav", ".mp3", ".ogg", ".m4a", ".aac", ".aiff", ".au"}


def decode(path: Path, sample_rate: int) -> np.ndarray:
    """Decode any format to mono 16-bit PCM at ``sample_rate`` via ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
         "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-"],
        capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{path}: ffmpeg failed: {proc.stderr.decode()[:200]}")
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.int32)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="directory of audio files, searched recursively")
    p.add_argument("--out", required=True, help="output directory for the WAVs")
    p.add_argument("-n", "--n-clips", type=int, default=300)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--sample-rate", type=int, default=None)
    p.add_argument("--skip", type=float, default=0.5,
                   help="seconds to drop from the head of each file, to step "
                        "past the leading silence most recordings begin with")
    p.add_argument("--min-rms", type=float, default=200.0,
                   help="reject clips quieter than this, they carry no signal")
    args = p.parse_args(argv)

    cfg = Config()
    sr = args.sample_rate or cfg.sample_rate
    n_samples = int(sr * (args.duration or cfg.duration))
    skip = int(sr * args.skip)

    files = sorted(f for f in Path(args.source).rglob("*")
                   if f.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        print(f"no audio files under {args.source}", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.wav"):
        stale.unlink()

    kept, rejected = 0, 0
    for f in files:
        if kept >= args.n_clips:
            break
        try:
            x = decode(f, sr)
        except RuntimeError as exc:
            print(f"  skip {f.name}: {exc}", file=sys.stderr)
            continue
        if len(x) < skip + n_samples:
            rejected += 1
            continue
        clip = x[skip:skip + n_samples]
        if np.sqrt(np.mean(clip.astype(float) ** 2)) < args.min_rms:
            rejected += 1
            continue
        write_wav(out / f"{kept:04d}_{f.stem}.wav", clip, sr)
        kept += 1
        if kept % 50 == 0:
            print(f"  {kept} clips")

    print(f"\nwrote {kept} clips of {args.duration or cfg.duration}s @ {sr} Hz to {out}")
    print(f"({rejected} source files rejected as too short or too quiet, "
          f"{len(files)} scanned)")
    if kept < args.n_clips:
        print(f"warning: asked for {args.n_clips}, only {kept} usable files found",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

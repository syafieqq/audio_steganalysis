"""Cover corpus handling.

The paper trains on INRIA Holidays and tests on UCID.  There is no equivalent
audio corpus on this machine, so the module does two things:

  * ``load_wav_corpus`` reads real 16-bit PCM WAV files from a directory, which
    is what you should use for a publishable result (ECS-50, GTZAN, LibriSpeech
    and TIMIT are all suitable);
  * ``synthetic_corpus`` generates a reproducible surrogate corpus of harmonic
    plus noise plus transient signals so the pipeline runs end to end without a
    download.

Results produced from the surrogate corpus are a sanity check on the pipeline,
not a claim about real recordings.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .config import Config
from .transform import analyse, synthesise, to_int16


def codec_roundtrip(x: np.ndarray, cfg: Config) -> np.ndarray:
    """Make a carrier that is already coded, the analogue of "the cover is a JPEG".

    In the paper every cover is a JPEG, so F5 rewrites coefficients that are
    already quantised and the only cover-to-stego difference is the payload.
    Embedding F5-A into raw PCM would instead leave the fingerprint of the
    quantisation round trip itself on every sample, which the classifier would
    detect as a trivial artefact rather than as steganography.  Passing the
    cover through analysis and synthesis first removes that confound: the
    transform is then near-idempotent, exactly as JPEG recompression is.
    """
    y = synthesise(analyse(x, cfg), cfg)
    src = np.asarray(x, dtype=np.int32)
    return np.concatenate([y, src[len(y):]])


def read_wav(path) -> tuple:
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM is supported")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
        return data.astype(np.int32), w.getframerate()


def write_wav(path, x: np.ndarray, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(np.asarray(x, dtype="<i2").tobytes())


def load_wav_corpus(directory, cfg: Config, limit=None, coded=True) -> list:
    """Load 16-bit WAVs, resampling to ``cfg.sample_rate`` when they differ.

    Files shorter than one clip are rejected rather than zero-padded: padding
    would append perfectly silent samples whose LSB plane is a constant zero,
    which the LSB-plane features would read as a strong cover signature that no
    real recording has.
    """
    files = sorted(p for p in Path(directory).rglob("*.wav"))
    if not files:
        raise ValueError(f"no .wav files found under {directory}")

    n_samples = int(cfg.sample_rate * cfg.duration)
    clips, short = [], 0
    for path in files:
        if limit is not None and len(clips) >= limit:
            break
        x, sr = read_wav(path)
        if sr != cfg.sample_rate:
            x = resample(x, sr, cfg.sample_rate)
        if len(x) < n_samples:
            short += 1
            continue
        clip = np.asarray(x[:n_samples], dtype=np.int32)
        clips.append(codec_roundtrip(clip, cfg) if coded else clip)

    if not clips:
        raise ValueError(
            f"every file under {directory} is shorter than {cfg.duration}s "
            f"at {cfg.sample_rate} Hz; use fetch_corpus.py to cut fixed-length clips")
    if limit is not None and len(clips) < limit:
        print(f"warning: asked for {limit} clips, {directory} yielded {len(clips)} "
              f"({short} files too short)")
    return clips


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(int(sr_in), int(sr_out))
    y = resample_poly(np.asarray(x, dtype=np.float64), sr_out // g, sr_in // g)
    return to_int16(y)


def synthetic_clip(index: int, cfg: Config) -> np.ndarray:
    """One reproducible surrogate cover clip: harmonics + formant-shaped noise
    + transients, with an amplitude envelope and mild vibrato."""
    rng = np.random.default_rng(1000 + index)
    n = int(cfg.sample_rate * cfg.duration)
    t = np.arange(n) / cfg.sample_rate

    f0 = rng.uniform(80.0, 320.0)
    vibrato = 1.0 + 0.004 * np.sin(2 * np.pi * rng.uniform(3.0, 7.0) * t)
    sig = np.zeros(n)
    for h in range(1, rng.integers(6, 14)):
        sig += (1.0 / h ** rng.uniform(0.8, 1.6)) * np.sin(
            2 * np.pi * f0 * h * t * vibrato + rng.uniform(0, 2 * np.pi))

    # coloured noise bed shaped by a one-pole low-pass
    noise = rng.standard_normal(n)
    a = rng.uniform(0.80, 0.98)
    for _ in range(2):
        noise = np.concatenate([[noise[0]], noise[1:] + a * noise[:-1]])
    noise /= np.abs(noise).max() + 1e-9
    sig = sig / (np.abs(sig).max() + 1e-9) + rng.uniform(0.05, 0.30) * noise

    # amplitude envelope with a few transients
    env = 0.4 + 0.6 * np.abs(np.sin(2 * np.pi * rng.uniform(0.4, 1.8) * t))
    for _ in range(rng.integers(2, 6)):
        p = rng.integers(0, n - 1)
        w = int(cfg.sample_rate * rng.uniform(0.004, 0.03))
        env[p:p + w] += np.linspace(1.4, 0.0, min(w, n - p))
    sig *= env

    peak = np.abs(sig).max() + 1e-9
    sig = sig / peak * rng.uniform(0.30, 0.85) * 32767

    # Real recordings are not loud everywhere.  Pauses and room tone are what
    # give the LSB plane its structure, and therefore what makes chi-square and
    # RS style analysis work at all; a clip that is loud end to end has a
    # maximally random LSB plane in which LSB replacement is invisible.
    for _ in range(rng.integers(2, 5)):
        start = int(rng.integers(0, n))
        width = int(cfg.sample_rate * rng.uniform(0.02, 0.15))
        end = min(start + width, n)
        if rng.random() < 0.4:
            sig[start:end] = 0.0                                   # digital silence
        else:
            sig[start:end] *= rng.uniform(0.0005, 0.005)           # room tone

    return to_int16(sig)


def synthetic_corpus(cfg: Config, n: int = None, coded: bool = True) -> list:
    clips = [synthetic_clip(i, cfg) for i in range(n or cfg.n_cover)]
    return [codec_roundtrip(c, cfg) for c in clips] if coded else clips

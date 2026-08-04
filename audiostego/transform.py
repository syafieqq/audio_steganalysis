"""Framed DCT analysis/synthesis and the audio analogue of JPEG calibration."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct

from .config import Config

INT16_MIN, INT16_MAX = -32768, 32767


def frame_signal(x: np.ndarray, frame_len: int) -> np.ndarray:
    """Split into non-overlapping frames, dropping the ragged tail."""
    n_frames = len(x) // frame_len
    if n_frames == 0:
        raise ValueError("signal shorter than one frame")
    return np.asarray(x[: n_frames * frame_len], dtype=np.float64).reshape(n_frames, frame_len)


def analyse(x: np.ndarray, cfg: Config) -> np.ndarray:
    """Time domain -> quantised DCT coefficients, shape (n_frames, frame_len).

    This is the audio counterpart of the quantised 8x8 DCT array of a JPEG.
    """
    frames = frame_signal(x, cfg.frame_len)
    coeffs = dct(frames, type=2, axis=1, norm="ortho")
    return np.round(coeffs / cfg.quant_table()[None, :])


def synthesise(q: np.ndarray, cfg: Config) -> np.ndarray:
    """Quantised DCT coefficients -> int16 time domain."""
    coeffs = q * cfg.quant_table()[None, :]
    frames = idct(coeffs, type=2, axis=1, norm="ortho")
    return to_int16(frames.reshape(-1))


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), INT16_MIN, INT16_MAX).astype(np.int32)


def calibrate(x: np.ndarray, cfg: Config) -> np.ndarray:
    """Audio analogue of the JPEG calibration of Section 3.5.

    The paper decompresses the stego JPEG to the spatial domain, crops 4 pixels
    horizontally and vertically so the 8x8 grid falls out of sync, then
    recompresses.  Here the decoded waveform is re-framed with a half-frame
    offset (``calib_shift``) and re-quantised, which desynchronises the frame
    grid in exactly the same way and yields an estimate of the cover signal.
    """
    shifted = np.asarray(x, dtype=np.float64)[cfg.calib_shift:]
    if len(shifted) < cfg.frame_len:
        shifted = np.asarray(x, dtype=np.float64)
    q = analyse(shifted, cfg)
    return synthesise(q, cfg)

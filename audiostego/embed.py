"""Four steganographic algorithms, the audio counterparts of the paper's set.

    paper (JPEG)                     here (16-bit PCM audio)
    ------------------------------   -----------------------------------------
    LSB replacement  (spatial)       LSB replacement on PCM samples
    LSB matching     (spatial)       +/-1 matching on PCM samples
    pixel value differencing (PVD)   sample value differencing (SVD)
    F5               (DCT)           F5-A: magnitude decrement of quantised DCT

All four embed a payload of ``cfg.embedding_rate`` (0.50 in the paper) times
the capacity of the carrier.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .transform import INT16_MAX, INT16_MIN, analyse, synthesise

ALGORITHMS = ("LSBR", "LSBM", "SVD", "F5A")

# Quantisation range table for sample value differencing.  Widths are powers of
# two so the payload per pair is log2(width), exactly as in Wu & Tsai's PVD.
# Widths saturate at 64 (6 bits) once the difference exceeds 63: in an 8-bit
# image PVD's widest range is naturally small, but letting the width grow with
# the 16-bit sample range would let one pair move by thousands of units, which
# is both audible and trivially detectable at any payload.
_SVD_MAX_WIDTH = 64
_SVD_SMALL = [(0, 7), (8, 15), (16, 31), (32, 63)]


def _bits(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, size=int(n), dtype=np.int64)


def _positions(capacity: int, rate: float, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    n = int(round(capacity * rate))
    if cfg.random_path:
        return rng.permutation(capacity)[:n]
    return np.arange(n)


def lsb_replacement(x: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    s = np.asarray(x, dtype=np.int32).copy()
    idx = _positions(len(s), cfg.embedding_rate, cfg, rng)
    s[idx] = (s[idx] & ~1) | _bits(len(idx), rng).astype(np.int32)
    return np.clip(s, INT16_MIN, INT16_MAX)


def lsb_matching(x: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    s = np.asarray(x, dtype=np.int32).copy()
    idx = _positions(len(s), cfg.embedding_rate, cfg, rng)
    msg = _bits(len(idx), rng).astype(np.int32)
    mismatch = (s[idx] & 1) != msg
    step = rng.choice(np.array([-1, 1], dtype=np.int32), size=len(idx))
    target = s[idx] + np.where(mismatch, step, 0)
    # keep the +/-1 move inside the representable range
    target = np.where(target > INT16_MAX, INT16_MAX - 1, target)
    target = np.where(target < INT16_MIN, INT16_MIN + 1, target)
    s[idx] = target
    return s


def _svd_range(d: int) -> tuple[int, int]:
    for lo, hi in _SVD_SMALL:
        if d <= hi:
            return lo, hi
    lo = (d // _SVD_MAX_WIDTH) * _SVD_MAX_WIDTH
    return lo, min(lo + _SVD_MAX_WIDTH - 1, 65535)


def sample_value_differencing(x: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Audio SVD: the PVD idea applied to consecutive-sample pairs.

    A large |s2 - s1| means a transient / high-energy region that tolerates more
    payload, the direct analogue of PVD's textured-versus-smooth pixel blocks.
    """
    s = np.asarray(x, dtype=np.int32).copy()
    n_pairs = len(s) // 2
    order = _positions(n_pairs, cfg.embedding_rate, cfg, rng)
    for p in order:
        i = 2 * int(p)
        s1, s2 = int(s[i]), int(s[i + 1])
        d = abs(s2 - s1)
        lo, hi = _svd_range(d)
        width = hi - lo + 1
        nbits = int(np.log2(width))
        if nbits <= 0:
            continue
        value = int(rng.integers(0, width))
        d_new = lo + value
        if d_new > hi:
            continue
        m = d_new - d
        if s2 >= s1:
            n1, n2 = s1 - int(np.ceil(m / 2)), s2 + int(np.floor(m / 2))
        else:
            n1, n2 = s1 + int(np.floor(m / 2)), s2 - int(np.ceil(m / 2))
        if INT16_MIN <= n1 <= INT16_MAX and INT16_MIN <= n2 <= INT16_MAX:
            s[i], s[i + 1] = n1, n2
    return s


def f5_audio(x: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """F5 in the transform domain: decrement the magnitude of non-zero
    quantised DCT coefficients, with shrinkage handling (re-embed on zero)."""
    src = np.asarray(x, dtype=np.int32)
    q = analyse(src, cfg)
    flat = q.reshape(-1).copy()

    def rebuild(coeffs):
        y = synthesise(coeffs, cfg)
        return np.concatenate([y, src[len(y):]])   # keep the ragged tail intact

    # AC coefficients only (mode 0 is the DC of the frame), non-zero carriers
    mode = np.tile(np.arange(cfg.frame_len), q.shape[0])
    usable = np.flatnonzero((mode > 0) & (flat != 0))
    if usable.size == 0:
        return rebuild(q)

    path = rng.permutation(usable)                       # PRNG-seeded random path
    n_msg = int(round(usable.size * cfg.embedding_rate))
    msg = _bits(n_msg, rng)

    bit_i, k = 0, 0
    while bit_i < n_msg and k < path.size:
        j = path[k]
        k += 1
        c = flat[j]
        if c == 0:                                       # shrunk earlier, skip
            continue
        lsb = int(abs(c)) & 1
        if lsb == msg[bit_i]:
            bit_i += 1
        else:
            flat[j] = c - np.sign(c)                     # |c| <- |c| - 1
            if flat[j] != 0:
                bit_i += 1                               # no shrinkage: bit sent
            # shrinkage -> same bit is re-embedded at the next carrier
    return rebuild(flat.reshape(q.shape))


_DISPATCH = {
    "LSBR": lsb_replacement,
    "LSBM": lsb_matching,
    "SVD": sample_value_differencing,
    "F5A": f5_audio,
}

DOMAIN = {"LSBR": "time", "LSBM": "time", "SVD": "time", "F5A": "transform"}


def embed(x: np.ndarray, algorithm: str, cfg: Config, seed: int) -> np.ndarray:
    if algorithm not in _DISPATCH:
        raise ValueError(f"unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}")
    return _DISPATCH[algorithm](x, cfg, np.random.default_rng(seed))

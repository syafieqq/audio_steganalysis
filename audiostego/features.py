"""337-dimensional blind steganalysis feature set for audio.

Groups 1-7 (274 dims) mirror Table 3 of the paper one for one, with the 8x8
DCT block replaced by the DCT frame and the block grid replaced by the frame
grid.  Groups 8-13 (63 dims) are the audio-specific descriptors proposed here:
they carry the perceptual and time-domain evidence that has no counterpart in
a still image.

Every vector is returned as the calibrated difference  F(x) - F(calib(x)),
i.e. equation (1) of the paper applied element-wise instead of collapsed to a
scalar L1 norm, so the discriminative structure survives.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from ._compat import mm
from .config import FEATURE_GROUPS, TOTAL_DIM, Config
from .transform import analyse, calibrate, frame_signal

# --------------------------------------------------------------------------
# group 1-3: first order, intra-frame
# --------------------------------------------------------------------------


def _hist(values: np.ndarray, r: int) -> np.ndarray:
    """Normalised histogram of integers clipped to [-r, r] -> 2r+1 bins."""
    v = np.clip(values.reshape(-1), -r, r).astype(np.int64) + r
    counts = np.bincount(v, minlength=2 * r + 1).astype(np.float64)
    total = counts.sum()
    return counts / total if total else counts


def global_histogram(q: np.ndarray, cfg: Config) -> np.ndarray:
    """11 values: the histogram of every quantised coefficient of the clip."""
    return _hist(q, cfg.hist_range)


def individual_histogram(q: np.ndarray, cfg: Config) -> np.ndarray:
    """55 values: a separate histogram for each of the 5 lowest modes."""
    return np.concatenate([_hist(q[:, k], cfg.hist_range)
                           for k in range(cfg.n_individual_modes)])


def dual_histogram(q: np.ndarray, cfg: Config) -> np.ndarray:
    """99 values: g^d_k, the spread of each value d over the 9 lower AC modes."""
    r = cfg.hist_range
    out = np.zeros((2 * r + 1, cfg.n_dual_modes), dtype=np.float64)
    n_frames = q.shape[0]
    for j, k in enumerate(range(1, cfg.n_dual_modes + 1)):
        col = np.clip(q[:, k], -r, r).astype(np.int64) + r
        out[:, j] = np.bincount(col, minlength=2 * r + 1) / max(n_frames, 1)
    return out.reshape(-1)


# --------------------------------------------------------------------------
# group 4-6: second order, inter-frame
# --------------------------------------------------------------------------


def cooccurrence(q: np.ndarray, cfg: Config) -> np.ndarray:
    """25 values: joint distribution of the same mode in adjacent frames."""
    r = cfg.cooc_range
    size = 2 * r + 1
    if q.shape[0] < 2:
        return np.zeros(size * size)
    a = np.clip(q[:-1, :], -r, r).astype(np.int64) + r
    b = np.clip(q[1:, :], -r, r).astype(np.int64) + r
    flat = np.bincount((a * size + b).reshape(-1), minlength=size * size).astype(np.float64)
    return flat / flat.sum() if flat.sum() else flat


def framiness(x: np.ndarray, cfg: Config) -> np.ndarray:
    """2 values: the audio analogue of JPEG blockiness.

    Embedding perturbs the frames independently, so the waveform discontinuity
    at the frame boundaries grows - the same effect blockiness measures at the
    8x8 borders of a decompressed JPEG.
    """
    s = np.asarray(x, dtype=np.float64)
    n_frames = len(s) // cfg.frame_len
    if n_frames < 2:
        return np.zeros(2)
    edges = np.arange(1, n_frames) * cfg.frame_len
    jump = np.abs(s[edges] - s[edges - 1])
    interior = np.abs(np.diff(s))
    scale = interior.mean() + 1e-9
    return np.array([jump.mean() / scale, (jump ** 2).mean() / (scale ** 2)])


def variation(q: np.ndarray) -> np.ndarray:
    """1 value: total absolute change of the coefficients along time and
    frequency, normalised by the number of comparisons (equation 3)."""
    if q.shape[0] < 2 or q.shape[1] < 2:
        return np.zeros(1)
    t = np.abs(np.diff(q, axis=0)).sum()
    f = np.abs(np.diff(q, axis=1)).sum()
    n = (q.shape[0] - 1) * q.shape[1] + q.shape[0] * (q.shape[1] - 1)
    return np.array([(t + f) / n])


# --------------------------------------------------------------------------
# group 7: Markov, inter-frame
# --------------------------------------------------------------------------


def markov(q: np.ndarray, cfg: Config) -> np.ndarray:
    """81 values: average of four transition-probability matrices built from
    the horizontal (frequency), vertical (time), major- and minor-diagonal
    difference arrays, cropped to [-4, 4]."""
    r = cfg.markov_range
    size = 2 * r + 1
    if q.shape[0] < 3 or q.shape[1] < 3:
        return np.zeros(size * size)

    diffs = [
        q[:, :-1] - q[:, 1:],        # F_h : along frequency
        q[:-1, :] - q[1:, :],        # F_v : along time
        q[:-1, :-1] - q[1:, 1:],     # F_d : major diagonal
        q[1:, :-1] - q[:-1, 1:],     # F_m : minor diagonal
    ]
    axes = [1, 0, 0, 0]

    acc = np.zeros((size, size), dtype=np.float64)
    for d, axis in zip(diffs, axes):
        dc = np.clip(d, -r, r).astype(np.int64) + r
        if axis == 1:
            a, b = dc[:, :-1], dc[:, 1:]
        else:
            a, b = dc[:-1, :], dc[1:, :]
        joint = np.bincount((a * size + b).reshape(-1),
                            minlength=size * size).astype(np.float64).reshape(size, size)
        row = joint.sum(axis=1, keepdims=True)
        acc += np.divide(joint, row, out=np.zeros_like(joint), where=row > 0)
    return (acc / 4.0).reshape(-1)


# --------------------------------------------------------------------------
# groups 8-13: proposed audio-specific descriptors
# --------------------------------------------------------------------------


def _mel_filterbank(cfg: Config) -> np.ndarray:
    n_fft = cfg.mfcc_frame
    fmax = cfg.sample_rate / 2.0

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    edges = mel2hz(np.linspace(hz2mel(20.0), hz2mel(fmax), cfg.n_mel + 2))
    bins = np.floor((n_fft + 1) * edges / cfg.sample_rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((cfg.n_mel, n_fft // 2 + 1))
    for m in range(cfg.n_mel):
        lo, ctr, hi = bins[m], bins[m + 1], bins[m + 2]
        if ctr > lo:
            fb[m, lo:ctr] = (np.arange(lo, ctr) - lo) / (ctr - lo)
        if hi > ctr:
            fb[m, ctr:hi] = (hi - np.arange(ctr, hi)) / (hi - ctr)
    return fb


def _spectrogram(x: np.ndarray, cfg: Config) -> np.ndarray:
    s = np.asarray(x, dtype=np.float64) / 32768.0
    n, hop = cfg.mfcc_frame, cfg.mfcc_hop
    if len(s) < n:
        s = np.pad(s, (0, n - len(s)))
    starts = np.arange(0, len(s) - n + 1, hop)
    frames = np.stack([s[i:i + n] for i in starts]) * np.hanning(n)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1))


def mfcc_stats(x: np.ndarray, cfg: Config, fb: np.ndarray) -> np.ndarray:
    """26 values: mean and standard deviation of 13 MFCCs.

    Embedding leaves the coarse spectral envelope alone but perturbs the fine
    structure, so the *dispersion* of the cepstrum shifts even when its mean
    barely moves.  This is the descriptor an image feature set cannot express.
    """
    mag = _spectrogram(x, cfg)
    mel = np.log(mm(mag ** 2, fb.T) + 1e-10)
    c = dct(mel, type=2, axis=1, norm="ortho")[:, : cfg.n_mfcc]
    return np.concatenate([c.mean(axis=0), c.std(axis=0)])


def spectral_shape(x: np.ndarray, cfg: Config) -> np.ndarray:
    """10 values: mean and std of centroid, spread, roll-off, flatness, flux."""
    mag = _spectrogram(x, cfg) + 1e-10
    freqs = np.fft.rfftfreq(cfg.mfcc_frame, 1.0 / cfg.sample_rate)
    p = mag / mag.sum(axis=1, keepdims=True)

    centroid = mm(p, freqs)
    spread = np.sqrt(np.maximum(mm(p, freqs ** 2) - centroid ** 2, 0.0))
    cumulative = np.cumsum(p, axis=1)
    rolloff = freqs[np.argmax(cumulative >= 0.85, axis=1)]
    flatness = np.exp(np.log(mag).mean(axis=1)) / mag.mean(axis=1)
    flux = np.concatenate([[0.0], np.sqrt(((np.diff(p, axis=0)) ** 2).sum(axis=1))])

    return np.array([centroid.mean(), centroid.std(), spread.mean(), spread.std(),
                     rolloff.mean(), rolloff.std(), flatness.mean(), flatness.std(),
                     flux.mean(), flux.std()])


def temporal_energy(x: np.ndarray, cfg: Config) -> np.ndarray:
    """6 values: zero-crossing rate, RMS and the ZCR increment.

    +/-1 style embedding adds sign flips around the zero line, which raises the
    zero-crossing rate of low-amplitude passages measurably.
    """
    s = np.asarray(x, dtype=np.float64)
    frames = frame_signal(s, cfg.frame_len)
    zcr = (np.diff(np.sign(frames), axis=1) != 0).mean(axis=1)
    rms = np.sqrt((frames / 32768.0) ** 2 + 1e-12).mean(axis=1)
    dz = np.diff(zcr) if len(zcr) > 1 else np.zeros(1)
    return np.array([zcr.mean(), zcr.std(), rms.mean(), rms.std(),
                     np.abs(dz).mean(), dz.std()])


def lsb_plane(x: np.ndarray) -> np.ndarray:
    """6 values: statistics of the least-significant-bit plane itself.

    Bit ratio, run length, lag-1 autocorrelation, LSB entropy, the chi-square
    pair-of-values statistic and an RS-style regular/singular imbalance.  These
    are the sharpest evidence against LSB replacement and have no meaningful
    analogue in a block-DCT image feature set.
    """
    s = np.asarray(x, dtype=np.int64)
    b = (s & 1).astype(np.float64)
    p1 = b.mean()
    changes = np.count_nonzero(np.diff(b)) + 1
    run_len = len(b) / changes
    bc = b - p1
    denom = float(np.sum(bc * bc)) + 1e-12
    autocorr = float(np.sum(bc[:-1] * bc[1:]) / denom)
    p = np.clip([p1, 1 - p1], 1e-12, 1)
    entropy = float(-(p * np.log2(p)).sum())

    # chi-square over pairs of values (2i, 2i+1)
    vals = np.clip(s + 32768, 0, 65535)
    counts = np.bincount(vals, minlength=65536).astype(np.float64)
    even, odd = counts[0::2], counts[1::2]
    keep = (even + odd) > 4
    expected = (even[keep] + odd[keep]) / 2.0
    chi = float((((even[keep] - expected) ** 2) / expected).sum() / max(keep.sum(), 1))

    # RS-style imbalance: does a +1 flip smooth or roughen the signal?
    d0 = np.abs(np.diff(s)).sum()
    d1 = np.abs(np.diff(s ^ 1)).sum()
    rs = float((d1 - d0) / (d0 + 1e-9))
    return np.array([p1, run_len, autocorr, entropy, chi, rs])


def sample_difference_histogram(x: np.ndarray, cfg: Config) -> np.ndarray:
    """11 values: histogram of consecutive-sample differences over [-5, 5].

    This is the direct detector for sample value differencing, which reshapes
    exactly this distribution when it redistributes payload across a pair.
    """
    return _hist(np.diff(np.asarray(x, dtype=np.int64)), cfg.hist_range)


def residual_moments(q: np.ndarray) -> np.ndarray:
    """4 values: mean, variance, skewness and kurtosis of the coefficient
    residual, the higher-order statistics embedding drives toward Gaussian."""
    r = (q - np.round(q.mean(axis=0, keepdims=True))).reshape(-1)
    mu, sd = r.mean(), r.std() + 1e-9
    z = (r - mu) / sd
    return np.array([mu, sd ** 2, float((z ** 3).mean()), float((z ** 4).mean())])


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def raw_features(x: np.ndarray, cfg: Config, fb: np.ndarray) -> np.ndarray:
    q = analyse(x, cfg)
    parts = [
        global_histogram(q, cfg),
        individual_histogram(q, cfg),
        dual_histogram(q, cfg),
        cooccurrence(q, cfg),
        framiness(x, cfg),
        variation(q),
        markov(q, cfg),
        mfcc_stats(x, cfg, fb),
        spectral_shape(x, cfg),
        temporal_energy(x, cfg),
        lsb_plane(x),
        sample_difference_histogram(x, cfg),
        residual_moments(q),
    ]
    for (name, dim), part in zip(FEATURE_GROUPS, parts):
        if part.size != dim:
            raise AssertionError(f"{name}: expected {dim} dims, got {part.size}")
    return np.concatenate(parts)


def extract(x: np.ndarray, cfg: Config, fb: np.ndarray, calibrated: bool = True) -> np.ndarray:
    """Feature vector for one clip, calibrated by default (equation 1)."""
    f = raw_features(x, cfg, fb)
    if not calibrated:
        return f
    return f - raw_features(calibrate(x, cfg), cfg, fb)


def feature_names() -> list:
    names = []
    for group, dim in FEATURE_GROUPS:
        names.extend(f"{group}[{i}]" for i in range(dim))
    assert len(names) == TOTAL_DIM
    return names


def make_filterbank(cfg: Config) -> np.ndarray:
    return _mel_filterbank(cfg)

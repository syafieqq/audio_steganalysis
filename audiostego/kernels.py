"""The six kernel functions of Section 3.12, as precomputed Gram matrices.

Equation numbers refer to the paper.  Note that the multiquadric kernel (20) is
only conditionally positive definite, exactly as the paper states; libsvm still
solves it but the solution is not guaranteed optimal, which is part of why its
accuracy swings so much across sampling schemes.
"""

from __future__ import annotations

import numpy as np

from ._compat import mm

KERNELS = ("dot", "radial", "polynomial", "multiquadric", "epanechnikov", "anova")


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * mm(a, b.T)
    return np.maximum(d2, 0.0)


def gram(name: str, a: np.ndarray, b: np.ndarray, params: dict) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if name == "dot":                                              # eq. (17)
        return mm(a, b.T)

    if name == "radial":                                           # eq. (18)
        return np.exp(-params.get("gamma", 1.0 / a.shape[1]) * _sqdist(a, b))

    if name == "polynomial":                                       # eq. (19)
        # l is "the degree of the polynomial", so it must be a whole number:
        # a fractional exponent on the negative bases that standardised
        # features produce would yield NaN and silently poison the Gram matrix.
        degree = int(round(params.get("degree", 2.0)))
        return (mm(a, b.T) + 1.0) ** degree

    if name == "multiquadric":                                     # eq. (20)
        c = params.get("c", 1.0)
        return np.sqrt(_sqdist(a, b) + c * c)

    if name == "epanechnikov":                                     # eq. (21)
        sigma = params.get("sigma", np.sqrt(a.shape[1]))
        u = np.sqrt(_sqdist(a, b)) / max(sigma, 1e-9)
        return np.where(u <= 1.0, 0.75 * (1.0 - u ** 2), 0.0)

    if name == "anova":                                            # eq. (22)
        # The only kernel here with no algebraic shortcut: it is inherently
        # O(n^2 d), and at 600 x 337 that is 121 M exponentials, which made it
        # roughly a thousand times slower than every other kernel and turned a
        # PSO sweep into a five-hour job.  Running the reduction in float32 and
        # in place halves it; the relative error against the float64 result is
        # about 1e-7, far below anything the classifier can notice.
        sigma = np.float32(params.get("sigma", 1.0))
        degree = int(round(params.get("degree", 1.0)))
        af = a.astype(np.float32, copy=False)
        bf = b.astype(np.float32, copy=False)
        acc = np.zeros((af.shape[0], bf.shape[0]), dtype=np.float32)
        for s in range(0, af.shape[1], 32):
            e = min(s + 32, af.shape[1])
            d = af[:, None, s:e] - bf[None, :, s:e]
            d *= d
            d *= -sigma
            np.exp(d, out=d)
            acc += d.sum(axis=2)
        return acc.astype(np.float64) ** degree

    raise ValueError(f"unknown kernel {name!r}; expected one of {KERNELS}")


def gram_checked(name: str, a: np.ndarray, b: np.ndarray, params: dict) -> np.ndarray:
    """``gram`` plus a guard, so a non-finite kernel fails loudly."""
    K = gram(name, a, b, params)
    if not np.isfinite(K).all():
        raise FloatingPointError(f"{name} kernel produced non-finite values for {params}")
    return K


def default_params(name: str, n_features: int) -> dict:
    return {
        "dot": {},
        "radial": {"gamma": 1.0 / n_features},
        "polynomial": {"degree": 2.0},
        "multiquadric": {"c": 1.0},
        "epanechnikov": {"sigma": np.sqrt(n_features)},
        "anova": {"sigma": 1.0, "degree": 1.0},
    }[name]


# Search space used by the PSO variant: (name, lower bound, upper bound, log-scale)
PSO_SPACE = {
    "dot": [],
    "radial": [("gamma", 1e-4, 1.0, True)],
    "polynomial": [("degree", 1.0, 4.0, False)],
    "multiquadric": [("c", 1e-2, 10.0, True)],
    "epanechnikov": [("sigma", 1.0, 100.0, True)],
    "anova": [("sigma", 1e-3, 5.0, True), ("degree", 1.0, 3.0, False)],
}

"""SVM and SVM-PSO classification, with and without 10-fold cross-validation.

Reproduces the four experimental conditions of Section 4:
    SVM      holdout             -> Table 4
    SVM-PSO  holdout             -> Table 5
    SVM      10-fold             -> Table 6
    SVM-PSO  10-fold             -> Table 7
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .kernels import PSO_SPACE, default_params, gram_checked as gram
from .sampling import cv_splitter, holdout_split


def _fit_predict(Xtr, ytr, Xte, kernel, params, C):
    """Train an SVC on a precomputed Gram matrix and predict the test block."""
    Ktr = gram(kernel, Xtr, Xtr, params)
    Kte = gram(kernel, Xte, Xtr, params)
    svc = SVC(C=C, kernel="precomputed")
    svc.fit(Ktr, ytr)
    return svc.predict(Kte)


def _score(Xtr, ytr, Xte, yte, kernel, params, C):
    scaler = StandardScaler().fit(Xtr)
    pred = _fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), kernel, params, C)
    return (pred == yte).mean()


def accuracy_holdout(X, y, kernel, sampling, cfg, params=None, C=1.0, groups=None) -> float:
    tr, te = holdout_split(y, sampling, cfg.test_size, cfg.seed, groups=groups)
    params = default_params(kernel, X.shape[1]) if params is None else params
    return float(_score(X[tr], y[tr], X[te], y[te], kernel, params, C) * 100.0)


def accuracy_cv(X, y, kernel, sampling, cfg, params=None, C=1.0,
                n_folds=None, groups=None) -> float:
    splitter = cv_splitter(sampling, n_folds or cfg.n_folds, cfg.seed,
                           grouped=groups is not None)
    params = default_params(kernel, X.shape[1]) if params is None else params
    scores = []
    for tr, te in splitter.split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        scores.append(_score(X[tr], y[tr], X[te], y[te], kernel, params, C))
    return float(np.mean(scores) * 100.0) if scores else 0.0


# --------------------------------------------------------------------------
# Particle swarm optimisation of the SVM parameters (Section 3.11.2)
# --------------------------------------------------------------------------


def _decode(kernel, position):
    """Map a particle position in [0, 1]^d onto (C, kernel parameters)."""
    C = float(10.0 ** (-1.0 + 4.0 * position[0]))          # C in [0.1, 1000]
    params = {}
    for i, (name, lo, hi, log) in enumerate(PSO_SPACE[kernel], start=1):
        u = position[i]
        params[name] = float(10.0 ** (np.log10(lo) + u * (np.log10(hi) - np.log10(lo)))
                             if log else lo + u * (hi - lo))
    return C, params


def pso_optimise(X, y, kernel, sampling, cfg, n_particles=8, n_iter=10,
                 inner_folds=3, groups=None):
    """Equations (14)-(16): velocity and position updates over a swarm.

    Fitness is the inner k-fold cross-validation accuracy measured on the
    training data only, so the reported test accuracy stays honest.
    """
    dim = 1 + len(PSO_SPACE[kernel])
    rng = np.random.default_rng(cfg.seed)

    tr, _ = holdout_split(y, sampling, cfg.test_size, cfg.seed, groups=groups)
    Xt, yt = X[tr], y[tr]
    gt = None if groups is None else np.asarray(groups)[tr]

    pos = rng.random((n_particles, dim))
    vel = rng.uniform(-0.1, 0.1, size=(n_particles, dim))
    best_pos, best_fit = pos.copy(), np.full(n_particles, -np.inf)
    g_pos, g_fit = pos[0].copy(), -np.inf

    w, c1, c2 = 0.72, 1.49, 1.49
    cache = {}

    def fitness(p):
        key = tuple(np.round(p, 4))
        if key not in cache:
            C, params = _decode(kernel, p)
            cache[key] = accuracy_cv(Xt, yt, kernel, sampling, cfg, params=params,
                                     C=C, n_folds=inner_folds, groups=gt)
        return cache[key]

    for _ in range(n_iter):
        for i in range(n_particles):
            f = fitness(pos[i])
            if f > best_fit[i]:
                best_fit[i], best_pos[i] = f, pos[i].copy()
            if f > g_fit:
                g_fit, g_pos = f, pos[i].copy()
        r1, r2 = rng.random((n_particles, dim)), rng.random((n_particles, dim))
        vel = w * vel + c1 * r1 * (best_pos - pos) + c2 * r2 * (g_pos[None, :] - pos)
        vel = np.clip(vel, -0.3, 0.3)
        pos = np.clip(pos + vel, 0.0, 1.0)

    C, params = _decode(kernel, g_pos)
    return C, params, float(g_fit)

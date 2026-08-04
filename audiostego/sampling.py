"""The four sampling schemes of Section 3.13.

    linear      sequential split, no permutation (the paper's "linear sampling
                method", which leaves the class ordering intact)
    shuffle     random permutation before splitting (the "padding" approach)
    stratified  class proportions preserved, order otherwise kept
    automatic   stratified *and* shuffled - the fully automatic scheme

Two split modes are available.

``groups=None`` reproduces the paper exactly: rows are split independently of
which clip they came from.  Be aware that this lets a cover and the stego made
*from that same cover* land on opposite sides of the split, which inflates
accuracy - the paper sidesteps the issue by training on INRIA and testing on
UCID, two disjoint corpora.

``groups=<clip id per row>`` enforces clip-disjoint splits, so a cover and its
own stego always travel together.  That is the leak-free estimate and the one
to quote.  Because every clip contributes exactly one cover and one stego,
grouping makes the split balanced by construction, so under grouping
``stratified`` behaves like ``linear`` and ``automatic`` like ``shuffle``.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

SAMPLINGS = ("linear", "shuffle", "stratified", "automatic")
_PERMUTING = ("shuffle", "automatic")


def _check(scheme: str) -> None:
    if scheme not in SAMPLINGS:
        raise ValueError(f"unknown sampling {scheme!r}; expected one of {SAMPLINGS}")


# --------------------------------------------------------------------------
# holdout
# --------------------------------------------------------------------------


def holdout_split(y: np.ndarray, scheme: str, test_size: float, seed: int, groups=None):
    _check(scheme)
    if groups is not None:
        return _grouped_holdout(groups, scheme, test_size, seed)

    n = len(y)
    n_test = max(int(round(n * test_size)), 1)
    rng = np.random.default_rng(seed)

    if scheme == "linear":
        idx = np.arange(n)
        return idx[:-n_test], idx[-n_test:]

    if scheme == "shuffle":
        idx = rng.permutation(n)
        return idx[:-n_test], idx[-n_test:]

    train, test = [], []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        if scheme == "automatic":
            cls_idx = rng.permutation(cls_idx)
        k = max(int(round(len(cls_idx) * test_size)), 1)
        test.append(cls_idx[-k:])
        train.append(cls_idx[:-k])
    return np.concatenate(train), np.concatenate(test)


def _grouped_holdout(groups: np.ndarray, scheme: str, test_size: float, seed: int):
    uniq = np.unique(groups)
    order = (np.random.default_rng(seed).permutation(uniq)
             if scheme in _PERMUTING else uniq)
    n_test = max(int(round(len(order) * test_size)), 1)
    test_groups = set(order[-n_test:].tolist())
    mask = np.array([g in test_groups for g in groups])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


# --------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------


class _GroupedKFold:
    """K-fold over whole clips, so no cover meets its own stego across folds."""

    def __init__(self, n_splits: int, shuffle: bool, seed: int):
        self.n_splits, self.shuffle, self.seed = n_splits, shuffle, seed

    def split(self, X, y, groups):
        uniq = np.unique(groups)
        if self.shuffle:
            uniq = np.random.default_rng(self.seed).permutation(uniq)
        for chunk in np.array_split(uniq, self.n_splits):
            held = set(chunk.tolist())
            mask = np.array([g in held for g in groups])
            yield np.flatnonzero(~mask), np.flatnonzero(mask)


def cv_splitter(scheme: str, n_folds: int, seed: int, grouped: bool = False):
    _check(scheme)
    shuffle = scheme in _PERMUTING
    if grouped:
        return _GroupedKFold(n_folds, shuffle, seed)
    if scheme in ("linear", "shuffle"):
        return KFold(n_splits=n_folds, shuffle=shuffle,
                     random_state=seed if shuffle else None)
    return StratifiedKFold(n_splits=n_folds, shuffle=shuffle,
                           random_state=seed if shuffle else None)

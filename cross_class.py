#!/usr/bin/env python3
"""Class-disjoint evaluation: the audio equivalent of the paper's INRIA -> UCID.

The paper trains on one corpus and tests on another, so nothing about the
specific photographs is shared between the two halves.  Every other experiment
here splits ESC-50 clip-disjointly, which is leak-free for the cover/stego pair
but still lets the classifier see chainsaws and roosters during both training
and testing.  This script closes that gap: ESC-50's 50 sound classes are split
into two disjoint halves, the detector trains on one half and is tested on the
other, and both directions are reported.

The class label is recovered from the ESC-50 filename convention
``{fold}-{clip}-{take}-{target}.wav``, which fetch_corpus.py preserves.

    python cross_class.py --audio-dir corpora/esc50 \\
           --sample-rate 44100 --duration 2.0 --n-cover 300 --rate 0.10
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audiostego import ALGORITHMS
from audiostego.classify import accuracy_cv
from audiostego.config import AUDIO_EXTRA_DIM, FEATURE_GROUPS, PAPER_MIRROR_DIM
from audiostego.kernels import default_params, gram_checked
from run_experiment import RESULTS, build_dataset, config_from_args, load_covers

KERNEL = "dot"


def class_labels(directory: Path, n: int) -> np.ndarray:
    """ESC-50 target index per clip, in the order load_wav_corpus yields them."""
    files = sorted(Path(directory).rglob("*.wav"))[:n]
    labels = []
    for f in files:
        stem = f.stem.split("_", 1)[-1]          # drop the fetch_corpus prefix
        parts = stem.split("-")
        if len(parts) < 4 or not parts[-1].isdigit():
            raise ValueError(
                f"{f.name}: not an ESC-50 filename, cannot recover the class. "
                "Class-disjoint evaluation needs a corpus with class labels.")
        labels.append(int(parts[-1]))
    return np.array(labels)


def holdout_by_class(X, y, train_rows, test_rows, kernel=KERNEL):
    scaler = StandardScaler().fit(X[train_rows])
    Xtr, Xte = scaler.transform(X[train_rows]), scaler.transform(X[test_rows])
    params = default_params(kernel, X.shape[1])
    svc = SVC(C=1.0, kernel="precomputed")
    svc.fit(gram_checked(kernel, Xtr, Xtr, params), y[train_rows])
    pred = svc.predict(gram_checked(kernel, Xte, Xtr, params))
    return float((pred == y[test_rows]).mean() * 100.0)


def evaluate(data, cols, clip_class, seed):
    """Both directions of a class-disjoint split, plus the leaky baseline."""
    classes = np.unique(clip_class)
    shuffled = np.random.default_rng(seed).permutation(classes)
    half_a = set(shuffled[: len(shuffled) // 2].tolist())

    out = {}
    for algo, (X, y, groups) in data.items():
        Xc = X[:, cols]
        in_a = np.array([g in half_a for g in clip_class[groups]])
        a2b = holdout_by_class(Xc, y, np.flatnonzero(in_a), np.flatnonzero(~in_a))
        b2a = holdout_by_class(Xc, y, np.flatnonzero(~in_a), np.flatnonzero(in_a))
        out[algo] = (a2b + b2a) / 2.0
    return out


def table(title, rows):
    print(f"\n{title}")
    header = f"  {'feature set':<32}" + "".join(f"{a:>9}" for a in ALGORITHMS) + f"{'mean':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, accs in rows:
        vals = [accs[a] for a in ALGORITHMS]
        print(f"  {label:<32}" + "".join(f"{v:>9.2f}" for v in vals)
              + f"{np.mean(vals):>9.2f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--n-cover", type=int, default=300)
    p.add_argument("--rate", type=float, default=0.10)
    p.add_argument("--sample-rate", type=int, default=None)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="_esc50")
    args = p.parse_args(argv)

    cfg = config_from_args(args)
    RESULTS.mkdir(exist_ok=True)

    clip_class = class_labels(Path(args.audio_dir), cfg.n_cover)
    n_classes = len(np.unique(clip_class))
    print("Class-disjoint evaluation (the INRIA -> UCID equivalent)")
    print(f"  corpus  {args.audio_dir}, {cfg.n_cover} covers over {n_classes} classes")
    print(f"  payload {cfg.embedding_rate:.0%}, {KERNEL} kernel, "
          f"train on half the classes, test on the other half, both directions\n")

    covers = load_covers(cfg, args.audio_dir)
    data = build_dataset(covers, cfg, calibrated=True, verbose=False)

    sl, start = {}, 0
    for name, dim in FEATURE_GROUPS:
        sl[name] = np.r_[start:start + dim]
        start += dim
    full = np.r_[0:PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM]
    sets = [
        (f"paper-mirror only ({PAPER_MIRROR_DIM})", np.r_[0:PAPER_MIRROR_DIM]),
        (f"audio-specific only ({AUDIO_EXTRA_DIM})",
         np.r_[PAPER_MIRROR_DIM:PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM]),
        (f"full set ({len(full)})", full),
    ]

    within = [(label, {algo: accuracy_cv(X[:, cols], y, KERNEL, "automatic", cfg, groups=g)
                       for algo, (X, y, g) in data.items()})
              for label, cols in sets]
    across = [(label, evaluate(data, cols, clip_class, cfg.seed)) for label, cols in sets]

    table("Clip-disjoint, classes shared (what every other table here reports)", within)
    table("Class-disjoint, train and test on different sounds", across)

    print("\nChange from sharing classes to not sharing them")
    header = f"  {'feature set':<32}" + "".join(f"{a:>9}" for a in ALGORITHMS) + f"{'mean':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for (label, w), (_, a) in zip(within, across):
        d = [a[k] - w[k] for k in ALGORITHMS]
        print(f"  {label:<32}" + "".join(f"{v:>+9.2f}" for v in d)
              + f"{np.mean(d):>+9.2f}")

    # per-group, to test whether MFCC really is the most content-dependent
    groups = [(f"{n} ({d})", np.r_[sl[n]]) for n, d in FEATURE_GROUPS
              if n in ("mfcc_stats", "spectral_shape", "temporal_energy",
                       "lsb_plane", "sample_difference_histogram",
                       "cooccurrence", "global_histogram")]
    gw = [(l, {a: accuracy_cv(X[:, c], y, KERNEL, "automatic", cfg, groups=g)
               for a, (X, y, g) in data.items()}) for l, c in groups]
    ga = [(l, evaluate(data, c, clip_class, cfg.seed)) for l, c in groups]
    print("\nPer-group drop when classes are no longer shared")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for (l, w), (_, a) in zip(gw, ga):
        d = [a[k] - w[k] for k in ALGORITHMS]
        print(f"  {l:<32}" + "".join(f"{v:>+9.2f}" for v in d) + f"{np.mean(d):>+9.2f}")

    out = RESULTS / f"cross_class{args.tag}.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "feature_set", *ALGORITHMS])
        w.writeheader()
        for split, rows in (("clip_disjoint", within + gw), ("class_disjoint", across + ga)):
            for label, accs in rows:
                w.writerow({"split": split, "feature_set": label,
                            **{k: round(v, 2) for k, v in accs.items()}})
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

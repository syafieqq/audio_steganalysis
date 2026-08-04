#!/usr/bin/env python3
"""Which features actually carry the evidence?

Three questions the paper cannot ask, because a JPEG has no waveform:

  1. how far do the 274 paper-mirror features get on their own?
  2. what do the 63 proposed audio-specific features add?
  3. which single group is doing the work for each embedding algorithm?

Also re-runs the calibration ablation of Section 3.5 in the audio setting.

    python ablation.py --n-cover 120 --rate 0.10
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from audiostego import ALGORITHMS, Config
from audiostego.classify import accuracy_cv
from audiostego.config import AUDIO_EXTRA_DIM, FEATURE_GROUPS, PAPER_MIRROR_DIM
from run_experiment import RESULTS, build_dataset, config_from_args, load_covers

KERNEL, SAMPLING = "dot", "automatic"


def group_slices():
    """Map each feature-group name onto its column slice."""
    out, start = {}, 0
    for name, dim in FEATURE_GROUPS:
        out[name] = slice(start, start + dim)
        start += dim
    return out


def evaluate(data, cols, cfg):
    return {algo: accuracy_cv(X[:, cols], y, KERNEL, SAMPLING, cfg, groups=g)
            for algo, (X, y, g) in data.items()}


def table(title, results):
    print(f"\n{title}")
    header = f"  {'feature set':<34}" + "".join(f"{a:>9}" for a in ALGORITHMS) + f"{'mean':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for label, accs in results:
        vals = [accs[a] for a in ALGORITHMS]
        print(f"  {label:<34}" + "".join(f"{v:>9.2f}" for v in vals)
              + f"{np.mean(vals):>9.2f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", default=None)
    p.add_argument("--n-cover", type=int, default=120)
    p.add_argument("--rate", type=float, default=0.10,
                   help="payload; use a low one so the groups can be told apart")
    p.add_argument("--sample-rate", type=int, default=None)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="", help="suffix for the output file")
    args = p.parse_args(argv)

    cfg = config_from_args(args)
    RESULTS.mkdir(exist_ok=True)

    print(f"Feature ablation - {KERNEL} kernel, {SAMPLING} sampling, "
          f"{cfg.n_folds}-fold, clip-disjoint")
    print(f"  corpus {args.audio_dir or 'synthetic surrogate'}, payload "
          f"{cfg.embedding_rate:.0%}, {cfg.n_cover} covers, "
          f"{cfg.duration}s @ {cfg.sample_rate} Hz\n")

    covers = load_covers(cfg, args.audio_dir)
    data = build_dataset(covers, cfg, calibrated=True, verbose=False)
    sl = group_slices()
    rows = []

    # ---- question 1 and 2: the two halves of the feature set
    paper = np.r_[0:PAPER_MIRROR_DIM]
    audio = np.r_[PAPER_MIRROR_DIM:PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM]
    halves = [
        (f"paper-mirror only ({PAPER_MIRROR_DIM})", evaluate(data, paper, cfg)),
        (f"audio-specific only ({AUDIO_EXTRA_DIM})", evaluate(data, audio, cfg)),
        (f"full set ({PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM})",
         evaluate(data, np.r_[0:PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM], cfg)),
    ]
    table("Paper-mirror versus proposed audio features", halves)
    rows += [{"experiment": "halves", "feature_set": k, **v} for k, v in halves]

    # ---- question 3: one group at a time
    singles = [(f"{name} ({dim})", evaluate(data, np.r_[sl[name]], cfg))
               for name, dim in FEATURE_GROUPS]
    singles.sort(key=lambda kv: -np.mean([kv[1][a] for a in ALGORITHMS]))
    table("Each feature group on its own (ranked by mean)", singles)
    rows += [{"experiment": "single_group", "feature_set": k, **v} for k, v in singles]

    # ---- calibration ablation (Section 3.5)
    uncal = build_dataset(covers, cfg, calibrated=False, verbose=False)
    full = np.r_[0:PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM]
    calib = [("with calibration", evaluate(data, full, cfg)),
             ("without calibration", evaluate(uncal, full, cfg))]
    table("Calibration ablation (Section 3.5)", calib)
    rows += [{"experiment": "calibration", "feature_set": k, **v} for k, v in calib]

    out = RESULTS / f"ablation{args.tag}.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["experiment", "feature_set", *ALGORITHMS])
        writer.writeheader()
        writer.writerows([{k: (round(v, 2) if isinstance(v, float) else v)
                           for k, v in r.items()} for r in rows])
    print(f"\nWrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""End-to-end audio blind-steganalysis experiment.

Reproduces the experimental grid of Shankar & Azhakath (2026) in the audio
domain: 4 embedding algorithms x 6 kernels x 4 sampling schemes, evaluated
with SVM and SVM-PSO, each with and without 10-fold cross-validation.

    python run_experiment.py                       # quick run, synthetic corpus
    python run_experiment.py --full                # whole grid, incl. SVM-PSO
    python run_experiment.py --audio-dir ./wavs    # real 16 kHz mono WAVs
    python run_experiment.py --paper-split         # row-level split as published
    python run_experiment.py --no-calibration      # ablation of Section 3.5
    python run_experiment.py --sweep               # payload sweep, best config
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from audiostego import ALGORITHMS, KERNELS, SAMPLINGS, Config, embed
from audiostego.classify import accuracy_cv, accuracy_holdout, pso_optimise
from audiostego.config import AUDIO_EXTRA_DIM, PAPER_MIRROR_DIM, TOTAL_DIM
from audiostego.dataset import load_wav_corpus, synthetic_corpus, write_wav
from audiostego.features import extract, make_filterbank

RESULTS = Path(__file__).parent / "results"


def config_from_args(args) -> Config:
    cfg = Config()
    for attr in ("n_cover", "sample_rate", "duration", "seed"):
        if getattr(args, attr, None):
            setattr(cfg, attr, getattr(args, attr))
    if getattr(args, "rate", None):
        cfg.embedding_rate = args.rate
    return cfg


def load_covers(cfg: Config, audio_dir):
    return (load_wav_corpus(audio_dir, cfg, limit=cfg.n_cover) if audio_dir
            else synthetic_corpus(cfg))


def build_dataset(covers, cfg: Config, calibrated: bool, verbose: bool):
    """Return {algorithm: (X, y, groups)}, y = 0 for cover and 1 for stego.

    ``groups`` is the index of the clip a row came from, so the splitters can
    keep a cover and its own stego on the same side of every split.
    """
    fb = make_filterbank(cfg)
    t0 = time.time()
    cover_feats = np.array([extract(c, cfg, fb, calibrated) for c in covers])
    if verbose:
        print(f"  cover      : {len(covers)} clips, {cover_feats.shape[1]} features "
              f"({time.time() - t0:.1f}s)")

    ids = np.arange(len(covers))
    data = {}
    for algo in ALGORITHMS:
        t0 = time.time()
        stego = [embed(c, algo, cfg, seed=cfg.seed + i) for i, c in enumerate(covers)]
        stego_feats = np.array([extract(s, cfg, fb, calibrated) for s in stego])
        X = np.nan_to_num(np.vstack([cover_feats, stego_feats]),
                          nan=0.0, posinf=0.0, neginf=0.0)
        y = np.concatenate([np.zeros(len(covers), int), np.ones(len(stego), int)])
        data[algo] = (X, y, np.concatenate([ids, ids]))
        if verbose:
            snr = np.mean([10 * np.log10(np.sum(c.astype(float) ** 2) /
                                         max(np.sum((s - c).astype(float) ** 2), 1e-9))
                           for s, c in zip(stego, covers)])
            print(f"  {algo:<10} : {len(stego)} stego clips, SNR {snr:5.1f} dB "
                  f"({time.time() - t0:.1f}s)")
    return data


def run_grid(data, cfg, classifier, use_cv, grouped, pso_particles, pso_iters, verbose):
    rows = []
    for algo, (X, y, g) in data.items():
        groups = g if grouped else None
        for kernel in KERNELS:
            for sampling in SAMPLINGS:
                params, C = None, 1.0
                if classifier == "SVM-PSO":
                    C, params, _ = pso_optimise(X, y, kernel, sampling, cfg,
                                                n_particles=pso_particles,
                                                n_iter=pso_iters, groups=groups)
                acc = (accuracy_cv(X, y, kernel, sampling, cfg, params, C, groups=groups)
                       if use_cv else
                       accuracy_holdout(X, y, kernel, sampling, cfg, params, C, groups=groups))
                rows.append({"algorithm": algo, "kernel": kernel, "sampling": sampling,
                             "classifier": classifier, "cross_validated": use_cv,
                             "grouped_split": grouped, "payload": cfg.embedding_rate,
                             "accuracy": round(acc, 2)})
        if verbose:
            best = max((r for r in rows if r["algorithm"] == algo),
                       key=lambda r: r["accuracy"])
            print(f"  {algo:<10} best {best['accuracy']:6.2f}%  "
                  f"({best['kernel']}, {best['sampling']})")
    return rows


def print_table(rows, title):
    print(f"\n{title}")
    width = 26 + 11 * len(SAMPLINGS)
    print("-" * width)
    print(f"{'':<12}{'kernel':<14}" + "".join(f"{s:>11}" for s in SAMPLINGS))
    lookup = {(r["algorithm"], r["kernel"], r["sampling"]): r["accuracy"] for r in rows}
    for algo in dict.fromkeys(r["algorithm"] for r in rows):
        for i, kernel in enumerate(KERNELS):
            cells = "".join(f"{lookup.get((algo, kernel, s), float('nan')):>11.2f}"
                            for s in SAMPLINGS)
            print(f"{algo if i == 0 else '':<12}{kernel:<14}{cells}")
    print("-" * width)


def run_sweep(covers, cfg, calibrated, grouped, rates):
    """Detection accuracy versus payload for the best kernel/sampling pair."""
    print("\nPayload sweep (dot kernel, automatic sampling, 10-fold)")
    header = "  " + f"{'payload':<10}" + "".join(f"{a:>10}" for a in ALGORITHMS)
    print(header)
    print("  " + "-" * (len(header) - 2))
    rows = []
    for rate in rates:
        swept = Config(**{**vars(cfg), "embedding_rate": rate})
        data = build_dataset(covers, swept, calibrated, verbose=False)
        cells = []
        for algo, (X, y, g) in data.items():
            acc = accuracy_cv(X, y, "dot", "automatic", swept,
                              groups=g if grouped else None)
            cells.append(acc)
            rows.append({"algorithm": algo, "kernel": "dot", "sampling": "automatic",
                         "classifier": "SVM", "cross_validated": True,
                         "grouped_split": grouped, "payload": rate,
                         "accuracy": round(acc, 2)})
        print(f"  {rate:<10.0%}" + "".join(f"{c:>10.2f}" for c in cells))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-dir", default=None,
                   help="directory of 16-bit mono WAVs at the configured rate")
    p.add_argument("--n-cover", type=int, default=None, help="number of cover clips")
    p.add_argument("--sample-rate", type=int, default=None,
                   help="clip sample rate; match the corpus so no resampling is "
                        "needed, since resampling rewrites the LSB plane")
    p.add_argument("--duration", type=float, default=None, help="clip length in seconds")
    p.add_argument("--rate", type=float, default=None, help="payload (paper: 0.50)")
    p.add_argument("--paper-split", action="store_true",
                   help="split rows as published instead of keeping each clip's "
                        "cover and stego together (inflates accuracy)")
    p.add_argument("--no-calibration", action="store_true",
                   help="ablate the calibration step of Section 3.5")
    p.add_argument("--full", action="store_true",
                   help="run all four conditions including the SVM-PSO variants")
    p.add_argument("--sweep", action="store_true", help="add a payload sweep")
    p.add_argument("--sweep-rates", type=float, nargs="+",
                   default=[0.02, 0.05, 0.10, 0.25, 0.50])
    p.add_argument("--pso-particles", type=int, default=8)
    p.add_argument("--pso-iters", type=int, default=8)
    p.add_argument("--save-samples", action="store_true",
                   help="write one cover/stego WAV pair per algorithm")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="", help="suffix for the output files")
    args = p.parse_args(argv)

    cfg = config_from_args(args)
    calibrated = not args.no_calibration
    grouped = not args.paper_split

    RESULTS.mkdir(exist_ok=True)
    print("Audio blind steganalysis - feature-based classification")
    print(f"  corpus        : {args.audio_dir or 'synthetic surrogate'} "
          f"({cfg.n_cover} covers, {cfg.duration}s @ {cfg.sample_rate} Hz)")
    print(f"  frame         : {cfg.frame_len} samples "
          f"(calibration shift {cfg.calib_shift})")
    print(f"  payload       : {cfg.embedding_rate:.0%}")
    print(f"  calibration   : {'on' if calibrated else 'OFF (ablation)'}")
    print(f"  split         : {'clip-disjoint (leak-free)' if grouped else 'row-level (as published)'}")
    print(f"  features      : {TOTAL_DIM} = {PAPER_MIRROR_DIM} paper-mirror "
          f"+ {AUDIO_EXTRA_DIM} audio-specific\n")

    covers = load_covers(cfg, args.audio_dir)
    print("Extracting features")
    data = build_dataset(covers, cfg, calibrated, verbose=True)

    if args.save_samples:
        write_wav(RESULTS / "cover.wav", covers[0], cfg.sample_rate)
        for algo in ALGORITHMS:
            write_wav(RESULTS / f"stego_{algo}.wav",
                      embed(covers[0], algo, cfg, cfg.seed), cfg.sample_rate)
        print(f"  wrote sample WAVs to {RESULTS}")

    conditions = [("SVM", False, "Table 4  - SVM, calibrated, holdout")]
    if args.full:
        conditions += [
            ("SVM-PSO", False, "Table 5  - SVM-PSO, calibrated, holdout"),
            ("SVM", True, "Table 6  - SVM, calibrated, 10-fold cross-validation"),
            ("SVM-PSO", True, "Table 7  - SVM-PSO, calibrated, 10-fold cross-validation"),
        ]
    else:
        conditions += [("SVM", True, "Table 6  - SVM, calibrated, 10-fold cross-validation")]

    all_rows = []
    for classifier, use_cv, title in conditions:
        print(f"\n{title}")
        rows = run_grid(data, cfg, classifier, use_cv, grouped,
                        args.pso_particles, args.pso_iters, verbose=True)
        print_table(rows, title)
        all_rows.extend(rows)

    if args.sweep:
        all_rows.extend(run_sweep(covers, cfg, calibrated, grouped, args.sweep_rates))

    tag = args.tag or ("" if calibrated else "_uncalibrated")
    csv_path = RESULTS / f"accuracy{tag}.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (RESULTS / f"config{tag}.json").write_text(json.dumps(vars(cfg), indent=2))

    print(f"\nWrote {len(all_rows)} results to {csv_path}")
    best = max(all_rows, key=lambda r: r["accuracy"])
    print(f"Best overall: {best['accuracy']:.2f}%  ({best['algorithm']}, "
          f"{best['kernel']} kernel, {best['sampling']} sampling, {best['classifier']}"
          f"{', 10-fold' if best['cross_validated'] else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

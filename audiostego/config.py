"""Global configuration for the audio blind-steganalysis pipeline.

Mirrors the JPEG setup of Shankar & Azhakath (2026) but in the audio domain:
the 8x8 DCT block becomes a FRAME_LEN-sample DCT-II frame, and the JPEG
quantisation table becomes a frequency-increasing quantisation ladder that
plays the role of a psychoacoustic step-size table.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    # ---- signal / framing (analogue of the 256x256 image cut into 8x8 blocks)
    sample_rate: int = 16000
    duration: float = 2.0          # seconds per clip
    frame_len: int = 512           # analogue of the 8x8 block (64 coefficients)
    calib_shift: int = 256         # frame_len // 2: analogue of the 4-pixel crop

    # ---- quantisation ladder (analogue of the JPEG quality table)
    q_base: float = 48.0           # step size of the DC / lowest band
    q_slope: float = 12.0          # extra coarseness at the Nyquist band

    # ---- feature ranges (kept identical to the paper)
    hist_range: int = 5            # first-order histograms over [-5, 5]  -> 11 bins
    n_individual_modes: int = 5    # 5 lowest-frequency points  -> 55
    n_dual_modes: int = 9          # 9 lower AC modes           -> 99
    cooc_range: int = 2            # co-occurrence over [-2, 2] -> 25
    markov_range: int = 4          # Markov over [-4, 4]        -> 81

    # ---- steganography
    embedding_rate: float = 0.50   # the paper uses a 50 % payload
    random_path: bool = True       # PRNG-scattered embedding

    # ---- audio-specific feature block
    n_mfcc: int = 13
    n_mel: int = 26
    mfcc_frame: int = 512
    mfcc_hop: int = 256

    # ---- experiment
    n_cover: int = 120
    test_size: float = 0.30
    n_folds: int = 10
    seed: int = 20260803

    def quant_table(self) -> np.ndarray:
        """Frequency-increasing quantisation steps, one per DCT mode."""
        k = np.arange(self.frame_len, dtype=np.float64) / max(self.frame_len - 1, 1)
        return self.q_base * (1.0 + self.q_slope * k)


DEFAULT = Config()

# Exact dimensionality of every feature group, so the totals can be asserted.
FEATURE_GROUPS = [
    ("global_histogram", 11),        # first order, intra-frame
    ("individual_histogram", 55),    # first order, intra-frame
    ("dual_histogram", 99),          # first order, intra-frame
    ("cooccurrence", 25),            # second order, inter-frame
    ("framiness", 2),                # second order, inter-frame
    ("variation", 1),                # second order, inter-frame
    ("markov", 81),                  # Markov, inter-frame
    ("mfcc_stats", 26),              # >>> proposed audio-specific block <<<
    ("spectral_shape", 10),
    ("temporal_energy", 6),
    ("lsb_plane", 6),
    ("sample_difference_histogram", 11),
    ("residual_moments", 4),
]

PAPER_MIRROR_DIM = sum(d for n, d in FEATURE_GROUPS[:7])   # 274
AUDIO_EXTRA_DIM = sum(d for n, d in FEATURE_GROUPS[7:])    # 63
TOTAL_DIM = PAPER_MIRROR_DIM + AUDIO_EXTRA_DIM             # 337

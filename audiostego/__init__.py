"""Blind steganalysis of audio by feature-based classification.

Audio counterpart of:
    D. D. Shankar and A. S. Azhakath, "Blind steganalysis-driven secure
    transmission validation using feature-based classification in JPEG images",
    Intelligent Systems with Applications 29 (2026) 200623.
"""

from .config import DEFAULT, FEATURE_GROUPS, TOTAL_DIM, Config
from .embed import ALGORITHMS, embed
from .features import extract, feature_names, make_filterbank
from .kernels import KERNELS
from .sampling import SAMPLINGS

__all__ = [
    "Config", "DEFAULT", "FEATURE_GROUPS", "TOTAL_DIM",
    "ALGORITHMS", "embed",
    "extract", "feature_names", "make_filterbank",
    "KERNELS", "SAMPLINGS",
]

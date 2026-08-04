"""Small numerical helpers.

``mm`` exists because NumPy 2.x on macOS raises spurious divide-by-zero,
overflow and invalid warnings from ``@`` when it dispatches to the Accelerate
BLAS.  The results are correct to machine precision (verified against
``np.einsum``); only the reported floating-point flags are wrong, so they are
masked at the call site rather than globally.
"""

from __future__ import annotations

import numpy as np


def mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        return np.asarray(a) @ np.asarray(b)

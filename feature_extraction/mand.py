"""MAND feature (Xu et al. 2026, Commun. Biol., doi:10.1038/s42003-026-10144-9).

Mean over each 10-ms bin of |x[t] - x[t - n]| on the raw, common-average-referenced signal, with lag
n = round(fs / (2 f_c)): lag 9 at 24.4 kHz (f_c 1.36 kHz, matching the published lag 11 at 30 kHz).
"""
import numpy as np

from preprocessing.raw_front_end import binsum

LAGS = [5, 7, 9, 12, 15]


def mand_chunk(xc, tail, lag=9):
    """|x[t] - x[t - lag]| for one chunk of samples (samples x channels). `tail` holds the last `lag` samples of
    the previous chunk (None for the first chunk, which repeats its first sample). Returns (values, new tail)."""
    if tail is None:
        tail = np.repeat(xc[:1], lag, 0)
    xe = np.vstack([tail, xc])
    return np.abs(xe[lag:] - xe[:-lag]), xc[-lag:]


def accumulate_mand(xc, tail, B, out, lag=9):
    """Add per-bin sums of MAND to `out` (divide by the number of samples per bin afterwards)."""
    v, tail = mand_chunk(xc, tail, lag)
    binsum(v, B, out)
    return tail

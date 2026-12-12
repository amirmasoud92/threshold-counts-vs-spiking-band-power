"""Spike-tail index of each electrode and the spike-tail fraction of an array-session.

For stationary Gaussian noise, downward crossings of -k sigma occur at nu(k) = nu0 exp(-k^2 / 2). The tail
index compares the observed -4.5 sigma rate with its Gaussian extrapolation from the -3 sigma rate:
TI = log10((r4.5 + 0.01) / (r3 exp(-(4.5^2 - 3^2) / 2) + 0.01)); TI > 1 marks a -4.5 sigma rate more than
about ten times the Gaussian expectation (a spike tail).
"""
import numpy as np

THRESHOLDS = ["tx_3", "tx_3_5", "tx_4", "tx_4_5", "tx_5", "tx_5_5"]
K = np.array([3, 3.5, 4, 4.5, 5, 5.5])
RATE_COLS = ["r3", "r3_5", "r4", "r4_5", "r5", "r5_5"]


def electrode_rates(d, channels):
    """Mean crossing rate (Hz) of each electrode at the six released thresholds over the whole session."""
    return {f"r{k[3:]}": np.nan_to_num(np.asarray(d["neural"][k], np.float64)[:, channels]).mean(0) / 0.01 for k in THRESHOLDS}


def electrode_indices(E):
    """Add the tail index TI, the slope of log rate on k^2/2 (Gaussian: -1) and log10 r4.5 to an electrode table
    with columns r3 ... r5_5."""
    E = E.copy()
    E["TI"] = np.log10((E.r4_5 + 0.01) / (E.r3 * np.exp(-(4.5 ** 2 - 9) / 2) + 0.01))
    Y = np.log(E[RATE_COLS].values + 0.01); x = K ** 2 / 2; xc = x - x.mean()
    E["slope"] = ((Y - Y.mean(1, keepdims=True)) * xc).sum(1) / (xc ** 2).sum()
    E["lr45"] = np.log10(E.r4_5 + 0.01)
    return E


def array_predictors(E):
    """Array-session summaries over electrodes with r3 > 0.5 Hz; `frac_ti1` is the spike-tail fraction."""
    E = E[E.r3 > 0.5]
    return E.groupby(["session_id", "participant_id", "array"]).agg(
        TI=("TI", "median"), slope=("slope", "median"), lr45=("lr45", "median"),
        frac_ti1=("TI", lambda s: float((s > 1).mean())), n_el=("TI", "size")).reset_index()

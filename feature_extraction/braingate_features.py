"""Feature sets from the released 10-ms BrainGate features.

The release gives, per electrode and 10-ms bin, SBP (250-5000 Hz power, uV^2) and cumulative threshold-crossing
counts at -3 ... -5.5 sigma. The two-count set is the -4.5 sigma count and the -3 sigma-only count
(SUB = released -3 sigma count minus the -4.5 sigma count).
"""
import numpy as np

from preprocessing.normalisation import active_counts, active_power, causal_z, log_power, robust_causal

FEATURE_SETS = {"tx4.5": ["tx_4_5"], "tx3": ["tx_3"], "tx4.5+SUB": ["tx_4_5", "SUB"],
                "SBP_z": ["SBP_z"], "SBP_robust": ["SBP_robust"], "SBP_log": ["SBP_log"]}
SBP_NORMALISERS = ["SBP_z", "SBP_robust", "SBP_log"]


def array_features(d, channels):
    """Raw count and SBP features of one array (bins x electrodes) and the -3 sigma-only count."""
    raw = {k: np.nan_to_num(np.asarray(d["neural"][k], np.float64)[:, channels]) for k in ["tx_3", "tx_4_5", "sbp"]}
    raw["SUB"] = raw["tx_3"] - raw["tx_4_5"]
    return raw


def normalised_features(raw, bin_index, window):
    """Causally normalised features and their activity masks.

    Counts: causal_z. SBP under three causal normalisers: causal_z (SBP_z), the robust causal rule (SBP_robust)
    and causal_z of log SBP (SBP_log; the normaliser used for all reported SBP results)."""
    z = {k: causal_z(raw[k]) for k in ["tx_3", "tx_4_5", "SUB"]}
    act = {k: active_counts(raw[k], bin_index, window) for k in ["tx_3", "tx_4_5", "SUB"]}
    s = raw["sbp"]
    z["SBP_z"] = causal_z(s)
    z["SBP_robust"] = robust_causal(s)
    z["SBP_log"] = causal_z(log_power(s))
    for k in SBP_NORMALISERS:
        act[k] = active_power(s, bin_index, window)
    return z, act


def set_tensor(z, act, keys, bin_index):
    """Trials x bins x features tensor of one feature set (bins from trial start), active features only.
    Returns None if the set has no active feature."""
    m = np.concatenate([act[k] for k in keys])
    if m.sum() == 0:
        return None
    return np.concatenate([z[k][bin_index] for k in keys], 2)[:, :, m]

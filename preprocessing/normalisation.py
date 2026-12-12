"""Causal feature normalisation and activity masks (10-ms bins; statistics from the first 60 s and past samples only)."""
import numpy as np
from scipy.signal import lfilter

CAL = 6000  # first 60 s


def causal_z(F, tau_bins=3000):
    """Subtract an exponential moving mean (time constant 30 s, strictly past samples, initialised on the
    first 60 s) and divide by the SD of the first 60 s. The SD is floored at 0.1 x the median positive SD
    of the array so that sparse count channels stay bounded."""
    F = np.nan_to_num(np.asarray(F, float))
    a = 1.0 / tau_bins
    m0 = F[:CAL].mean(0); sd0 = F[:CAL].std(0)
    pos = sd0[sd0 > 0]
    sd0 = np.maximum(sd0, 0.1 * np.median(pos)) if pos.size else np.ones_like(sd0)
    m = lfilter([a], [1, -(1 - a)], F, axis=0, zi=((1 - a) * m0)[None])[0]
    m = np.vstack([m0[None], m[:-1]])  # strictly past
    return (F - m) / sd0


def robust_causal(F, tau_bins=3000, cap=100.0):
    """Causal form of the release's block-wise rule: centre by the median and scale by the robust SD
    (1.4826 x MAD) of the first 60 s, cap at +-100, subtract a 30-s exponential moving mean (past samples)
    and cap again."""
    F = np.nan_to_num(np.asarray(F, float))
    med = np.median(F[:CAL], 0)
    mad = 1.4826 * np.median(np.abs(F[:CAL] - med), 0)
    sd = F[:CAL].std(0)
    mad = np.where(mad > 0, mad, sd)
    pos = mad[mad > 0]
    mad = np.maximum(mad, 0.1 * np.median(pos)) if pos.size else np.ones_like(mad)
    z = np.clip((F - med) / mad, -cap, cap)
    a = 1.0 / tau_bins
    m = lfilter([a], [1, -(1 - a)], z, axis=0, zi=((1 - a) * z[:CAL].mean(0))[None])[0]
    m = np.vstack([z[:CAL].mean(0)[None], m[:-1]])
    return np.clip(z - m, -cap, cap)


def log_power(s):
    """Logarithm of a power feature, floored at its 0.1th percentile of positive values."""
    return np.log(np.maximum(s, np.percentile(s[s > 0], 0.1) if (s > 0).any() else 1e-12))


def floor_sd(s):
    """SD floor used for the frozen and once-renormalised regimes (as in `causal_z`)."""
    pos = s[s > 0]
    return np.maximum(s, 0.1 * np.median(pos)) if pos.size else np.ones_like(s)


def active_counts(raw, bin_index, window):
    """Count channels with a crossing in the decoding window on at least 5% of trials (no labels used)."""
    return (raw[bin_index][:, window].sum(1) > 0).mean(0) >= 0.05


def active_power(raw, bin_index, window):
    """Power channels with non-zero variance in the decoding window."""
    return raw[bin_index][:, window].reshape(-1, raw.shape[1]).std(0) > 0

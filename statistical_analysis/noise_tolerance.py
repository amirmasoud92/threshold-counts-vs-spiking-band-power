"""Tolerable added noise and the implied amplifier power (macaque raw recordings).

Tolerance of a session and feature set: the first added white-noise level (0-24 uV RMS after the 250-5000 Hz
filter) at which Kalman dSNR relative to the noiseless dSNR falls below 0.95, interpolated linearly between
levels; inf if not reached within 24 uV. Session bootstrap (95% percentile): medians of tolerances (10,000
resamples), and for SBP against the two-count set the amplifier-power ratio with intrinsic recording noise n0:
(s^2 + n0^2) / (t^2 + n0^2) (4000 resamples per n0).
Amplifier current at a given input-referred noise (Steyaert & Sansen NEF definition, 310 K):
I = pi U_T 4kT BW NEF^2 / (2 V^2), P = I V_DD.
"""
import math

import numpy as np
import pandas as pd

WHITE = {"white0": 0, "white2": 2, "white4": 4, "white6": 6, "white8": 8, "white12": 12, "white16": 16, "white24": 24}
K_B, Q_E = 1.380649e-23, 1.602176634e-19
UT, KT4 = K_B * 310 / Q_E, 4 * K_B * 310


def tol_curve(levels, y):
    below = np.flatnonzero(y < 0.95)
    if len(below) == 0:
        return np.inf
    k = below[0]
    if k == 0:
        return 0.0
    return float(levels[k - 1] + (0.95 - y[k - 1]) / (y[k] - y[k - 1]) * (levels[k] - levels[k - 1]))


def tolerances(W, conds=tuple(WHITE)):
    """W: dSNR indexed by (session_id, condition), one column per feature set. Returns tolerances and relative dSNR."""
    conds = list(conds)
    xs = np.array([WHITE[c] for c in conds], float)
    rel = W.div(W.xs("white0", level="condition"), level="session_id")
    out = {s: pd.Series({sid: tol_curve(xs, g[conds].values) for sid, g in rel[s].unstack("condition").iterrows()})
           for s in W.columns}
    return pd.DataFrame(out), rel


def median_tolerance_intervals(T, rng, B=10000):
    """Median tolerance per set with a 95% session bootstrap (one resample shared by all sets)."""
    n = len(T); bs = {s: [] for s in T.columns}
    for _ in range(B):
        ix = rng.integers(0, n, n)
        for s in T.columns:
            bs[s].append(np.median(T[s].values[ix]))
    return {s: (np.median(T[s]), *np.percentile(bs[s], [2.5, 97.5])) for s in T.columns}


def tolerance_ratio(a, b, rng, B=10000):
    """Ratio of median tolerances a / b with a 95% session bootstrap; per-session ratios of finite pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a)
    rr = np.median(a) / np.median(b) if np.median(b) > 0 else np.nan
    bb = []
    for _ in range(B):
        ix = rng.integers(0, n, n); ma, mb = np.median(a[ix]), np.median(b[ix])
        bb.append(ma / mb if mb > 0 else np.nan)
    fin = np.isfinite(a) & np.isfinite(b) & (b > 0)
    return rr, np.nanpercentile(bb, 2.5), np.nanpercentile(bb, 97.5), a[fin] / b[fin]


def power_ratio(a, b, rng, n0_values=(0, 2, 3, 5), B=4000):
    """Amplifier-power ratio (two counts b relative to SBP a) crediting intrinsic recording noise n0 (uV)."""
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a)
    sa, sb = np.median(a), np.median(b)
    out = {}
    for n0 in n0_values:
        bsr = []
        for _ in range(B):
            ix = rng.integers(0, n, n); ma, mb = np.median(a[ix]), np.median(b[ix])
            if np.isfinite(ma) and np.isfinite(mb):
                bsr.append((ma ** 2 + n0 ** 2) / (mb ** 2 + n0 ** 2))
        out[n0] = ((sa ** 2 + n0 ** 2) / (sb ** 2 + n0 ** 2), *np.percentile(bsr, [2.5, 97.5]))
    return out


def amp_uW(v_uv, nef=2.0, bw=4750.0, vdd=1.2):
    """Supply current (uA) and power (uW) of an amplifier with input-referred noise v_uv over bandwidth bw."""
    I = math.pi * UT * KT4 * bw * nef ** 2 / (2 * (v_uv * 1e-6) ** 2)
    return I * 1e6, I * vdd * 1e6


def noise_density(v_uv, gain_white, fs):
    """Input-referred white-noise density (nV/sqrt(Hz)) of a tolerance; gain_white: RMS of unit white noise after
    the 250-5000 Hz filter."""
    return v_uv / gain_white / math.sqrt(fs / 2) * 1e3

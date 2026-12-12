"""Change of the two-count / SBP ratio with time since implantation.

Per participant, within-array fixed effects (array means removed) of y = log(dSNR two counts / dSNR SBP_log)
on years since implant, alone or together with the share of tail-dominated electrodes (frac_ti1). Array-sessions
with Kalman SBP dSNR >= 0.5 and two-count dSNR > 0. Mean slope over participants with a participant bootstrap
95% interval (4000 resamples); % change per year = 100 (e^b - 1).
"""
import math

import numpy as np
import pandas as pd


def analysis_table(decoders, predictors):
    """decoders: Kalman rows (session_id, participant_id, day, array, set, dsnr); predictors: `array_predictors`."""
    D = decoders.pivot_table(index=["session_id", "participant_id", "day", "array"], columns="set",
                             values="dsnr").reset_index()
    D = D[(D.SBP_log >= 0.5) & (D["tx4.5+SUB"] > 0)].copy()
    D["y"] = np.log(D["tx4.5+SUB"] / D.SBP_log)
    M = D.merge(predictors, on=["session_id", "participant_id", "array"])
    M["years"] = M.day / 365.25
    return M


def within_array_slopes(g, xs, standardise=False, min_rows=15):
    """Least-squares coefficients of y on xs after removing array means (None if < 15 rows or a constant x)."""
    d = g[["y", "array"] + xs].dropna()
    if len(d) < min_rows:
        return None
    for v in xs:
        s = d[v].std()
        if not s > 0:
            return None
        if standardise:
            d[v] = (d[v] - d[v].mean()) / s
    dd = d[["y"] + xs] - d.groupby("array")[["y"] + xs].transform("mean")
    return np.linalg.lstsq(dd[xs].values, dd.y.values, rcond=None)[0]


def participant_slopes(M, xs=("years",), standardise=False):
    out = {p: within_array_slopes(g, list(xs), standardise) for p, g in M.groupby("participant_id")}
    return pd.Series({p: c[0] for p, c in out.items() if c is not None})


def mean_slope(b, rng, B=4000):
    """Mean of participant slopes, participant bootstrap 95% interval, and the implied % change per year."""
    b = np.asarray(b, float)
    bs = [b[rng.integers(0, len(b), len(b))].mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    pct = [100 * (math.exp(v) - 1) for v in (b.mean(), lo, hi)]
    return dict(slope=b.mean(), lo=lo, hi=hi, pct=pct[0], pct_lo=pct[1], pct_hi=pct[2], n_pos=int((b > 0).sum()))

"""Differences between feature sets expressed in SBP electrodes.

Kalman dSNR is computed for all usable electrodes (SBP active and at least one count feature active) and for
random subsets of 8-80 electrodes (4 draws per size; the same subsets for both sets). Per array-session with
SBP dSNR > 0.3, the SBP curve dSNR(N) (mean over draws) is interpolated linearly in log N:
  margin   : electrodes that can be removed from the full set before SBP loses 5% of its dSNR;
  deficit  : electrodes that can be removed from SBP's full set before its dSNR falls to that of the two-count
             set on all electrodes (0 if the two-count set matches or exceeds SBP).
Participant value: median over array-sessions.
"""
import numpy as np
import pandas as pd

from decoding.kalman import kalman_cv
from statistical_analysis.performance import dsnr

SIZES = [8, 16, 24, 32, 48, 64, 80]
DRAWS = 4


def electrode_subsets(usable, rng):
    """[(size label, draw, electrode indices)]; one generator per session."""
    subsets = [("all", -1, usable)]
    for N in SIZES:
        if N < len(usable):
            for dr in range(DRAWS):
                subsets.append((N, dr, np.sort(rng.choice(usable, N, replace=False))))
    return subsets


def scaling_dsnr(z, act, bin_index, Lo, folds, ws, rng):
    """Kalman dSNR of SBP_log and of the two-count set on each electrode subset of one array-session."""
    usable = np.flatnonzero(act["SBP_log"] & (act["tx_4_5"] | act["SUB"]))
    if len(usable) < 8:
        return []
    rows = []
    for N, dr, e in electrode_subsets(usable, rng):
        for sname, ks in [("SBP_log", ["SBP_log"]), ("tx4.5+SUB", ["tx_4_5", "SUB"])]:
            Xb = np.concatenate([z[k][bin_index][:, :, e][:, :, act[k][e]] for k in ks], 2)
            if Xb.shape[2] == 0:
                continue
            rows.append(dict(set=sname, n_electrodes=len(e), n_all=len(usable), size_label=str(N), draw=dr,
                             dsnr=dsnr(Lo, kalman_cv(Xb, Lo, folds, ws))))
    return rows


def inverse_curve(Ns, ys, target):
    """N (linear interpolation in log N) at which the curve first reaches `target`."""
    o = np.argsort(Ns); Ns, ys = np.asarray(Ns)[o], np.asarray(ys)[o]
    if target > ys[-1]:
        return np.nan
    if target <= ys[0]:
        return Ns[0]
    k = np.flatnonzero(ys >= target)[0]
    x0, x1, y0, y1 = np.log(Ns[k - 1]), np.log(Ns[k]), ys[k - 1], ys[k]
    return float(np.exp(x0 + (target - y0) / (y1 - y0) * (x1 - x0))) if y1 > y0 else float(Ns[k])


def deficits(D, min_sbp=0.3):
    """D: rows of `scaling_dsnr` with session_id, participant_id and array. Returns the array-session table and
    the relative curves (dSNR(N) / SBP dSNR on all electrodes)."""
    D = D.copy()
    D["N"] = np.where(D.size_label == "all", D.n_all, pd.to_numeric(D.size_label, errors="coerce"))
    rows, curves = [], []
    for (sid, arr), g in D.groupby(["session_id", "array"]):
        c = g.groupby(["set", "N"]).dsnr.mean().unstack(0)
        if "SBP_log" not in c or "tx4.5+SUB" not in c:
            continue
        nall = int(g.n_all.iloc[0]); sall = c.loc[nall, "SBP_log"]; tall = c.loc[nall, "tx4.5+SUB"]
        if not np.isfinite(sall) or sall <= min_sbp:
            continue
        curve = c.SBP_log.dropna()
        n95 = inverse_curve(curve.index.values, curve.values, 0.95 * sall)
        ntwo = inverse_curve(curve.index.values, curve.values, tall)
        rows.append(dict(session_id=sid, participant_id=g.participant_id.iloc[0], array=arr, n_all=nall,
                         sbp_all=sall, two_all=tall, margin_el=nall - n95,
                         two_el=0.0 if tall >= sall else (np.nan if np.isnan(ntwo) else max(0.0, nall - ntwo))))
        for s in ["SBP_log", "tx4.5+SUB"]:
            for N, v in c[s].dropna().items():
                curves.append(dict(participant_id=g.participant_id.iloc[0], session_id=sid, array=arr, set=s,
                                   N="all" if N == nall else str(int(N)), rel=v / sall))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def participant_summary(R, C):
    """Participant medians of margin and deficit, and participant-median curves."""
    pm = R.groupby("participant_id")[["margin_el", "two_el"]].median()
    cm = C.groupby(["set", "participant_id", "N"]).rel.median().unstack("N")
    return pm, cm

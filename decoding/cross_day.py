"""Decoder reuse across days.

A decoder trained and calibrated on all trials of day i is applied unchanged to the first later session of
the same array in each gap bin (1-3, 4-10, 11-30, 31-90, 91-180, 181-365 days). Test-day normalisation (no
labels of day j are used):
  frozen   : day i's mean and SD of the first 60 s
  renorm60 : day j's own mean and SD of the first 60 s (once-renormalised)
  causal   : continuous causal normalisation within day j (as within sessions)
The decoder of day i is trained with the same normalisation type applied to day i. The decoder uses the
features active on day i. Reference: within-day cross-validated dSNR of day j (continuous normalisation).
"""
import numpy as np

from decoding.kalman import kalman_cv, kalman_fit_apply
from decoding.ridge import ridge_cv, ridge_fit_apply
from feature_extraction.braingate_features import array_features
from preprocessing.normalisation import CAL, active_counts, active_power, causal_z, floor_sd, log_power
from statistical_analysis.performance import dsnr

GAPS = [(1, 3), (4, 10), (11, 30), (31, 90), (91, 180), (181, 365)]
SETS = {"SBP_log": ["LSBP"], "tx4.5+SUB": ["tx_4_5", "SUB"], "tx4.5": ["tx_4_5"]}
MODES = ["frozen", "renorm60", "causal"]


def session_array(d, channels, trials):
    """Per array-session inputs: raw (R_) and causally normalised (Z_) bins from trial onset, window means for
    ridge (W_, ZW_), first-60-s mean and SD (m_, s_) and activity masks (A_). Stored precision as used:
    counts float16, log SBP and normalised values float32."""
    bidx, ws = trials["bin_index"], trials["window"]
    raw = array_features(d, channels)
    raw["LSBP"] = log_power(raw["sbp"])
    act = {k: active_counts(raw[k], bidx, ws) for k in ["tx_4_5", "SUB"]}
    act["LSBP"] = active_power(raw["sbp"], bidx, ws)
    out = dict(Lo=trials["label"], folds=trials["folds"], ws=ws)
    for k in ["tx_4_5", "SUB", "LSBP"]:
        F = raw[k]; Z = causal_z(F)
        out["R_" + k] = F[bidx].astype(np.float32 if k == "LSBP" else np.float16)
        out["Z_" + k] = Z[bidx].astype(np.float32)
        out["W_" + k] = F[bidx][:, ws].mean(1).astype(np.float32)
        out["ZW_" + k] = Z[bidx][:, ws].mean(1).astype(np.float32)
        out["m_" + k] = F[:CAL].mean(0); out["s_" + k] = F[:CAL].std(0)
        out["A_" + k] = act[k]
    return out


def features(S, sname, mask_src, mode, cal_src, decoder="kalman"):
    """Features of session S for one regime, using the masks of the training day and the calibration statistics
    of `cal_src`. Kalman: trials x bins x features; ridge: trials x features (window means)."""
    cols = []
    for k in SETS[sname]:
        m = mask_src["A_" + k]
        if mode == "causal":
            v = S[("Z_" if decoder == "kalman" else "ZW_") + k]
            cols.append(v[..., m].astype(np.float64))
        else:
            mu, sd = cal_src["m_" + k][m], floor_sd(cal_src["s_" + k])[m]
            v = S[("R_" if decoder == "kalman" else "W_") + k]
            cols.append((v[..., m].astype(np.float64) - mu) / sd)
    return np.concatenate(cols, -1)


def test_days(days, ii):
    """Index of the first later session in each gap bin after session ii (days sorted)."""
    tests = []
    for lo, hi in GAPS:
        js = [jj for jj in range(ii + 1, len(days)) if lo <= days[jj] - days[ii] <= hi]
        if js:
            tests.append(js[0])
    return tests


def transfer(Si, Sj, sname, mode, decoder="kalman"):
    """Cross-day dSNR of the day-i decoder on day j under one normalisation regime."""
    Xi = features(Si, sname, Si, mode, Si, decoder)
    Xj = features(Sj, sname, Si, mode, Si if mode == "frozen" else Sj, decoder)
    if decoder == "kalman":
        D = kalman_fit_apply(Xi, Si["Lo"], Xj, Si["ws"])
    else:
        D = ridge_fit_apply(Xi, Si["Lo"], Xj)
    return dsnr(Sj["Lo"], D)


def within_day(Sj, sname, decoder="kalman"):
    X = features(Sj, sname, Sj, "causal", None, decoder)
    if X.shape[-1] == 0:
        return np.nan
    if decoder == "kalman":
        return dsnr(Sj["Lo"], kalman_cv(X, Sj["Lo"], Sj["folds"], Sj["ws"]))
    return dsnr(Sj["Lo"], ridge_cv(X, Sj["Lo"], Sj["folds"]))


def array_pairs(sessions, days, decoder="kalman"):
    """All training/test pairs of one array. `sessions`: list of `session_array` dicts sorted by day."""
    rows = []
    for ii in range(len(sessions)):
        Si = sessions[ii]
        for jj in test_days(days, ii):
            Sj = sessions[jj]
            if decoder == "kalman" and Si["ws"] != Sj["ws"]:
                continue
            for sname in SETS:
                if sum(Si["A_" + k].sum() for k in SETS[sname]) < 2:
                    continue
                w = within_day(Sj, sname, decoder)
                for mode in MODES:
                    rows.append(dict(day_train=days[ii], day_test=days[jj], gap=days[jj] - days[ii], set=sname, mode=mode,
                                     dsnr_cross=transfer(Si, Sj, sname, mode, decoder), dsnr_within=w))
    return rows

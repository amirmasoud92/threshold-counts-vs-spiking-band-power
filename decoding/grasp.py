"""Grip-type and load-force decoding in monkeys N and L.

Features z-scored over the session (logarithm first for power features) and averaged in a window after switch
release (SR): grip type SR to SR + 800 ms, load force SR + 300 to SR + 800 ms. Binary decoding with shrinkage
linear discriminant analysis (Ledoit-Wolf), 10-fold stratified cross-validation; d' of the cross-validated
discriminant projection. Intervals from 200 trial bootstraps stratified by trial type.
"""
import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold

TARGETS = {"grip": np.arange(0, 80), "force": np.arange(30, 80)}  # 10-ms bins after SR


def dprime_cv(X, y, seed):
    skf = StratifiedKFold(10, shuffle=True, random_state=seed); proj = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit((X[tr] - mu) / sd, y[tr])
        proj[te] = m.decision_function((X[te] - mu) / sd)
    a, b = proj[y == 1], proj[y == 0]
    return (a.mean() - b.mean()) / np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))


def session_z(v, log):
    v = v.astype(float)
    if log:
        v = np.log(np.maximum(v, np.percentile(v[v > 0], 0.1)))
    s = v.std(0); s[s == 0] = 1
    return (v - v.mean(0)) / s


def stratified_boot(trial_type, rng, n_boot=200):
    """Trial indices of each bootstrap, resampled within trial type."""
    return [np.concatenate([rng.choice(np.flatnonzero(trial_type == t), (trial_type == t).sum()) for t in np.unique(trial_type)])
            for _ in range(n_boot)]

"""Ridge regression on window-averaged features.

Features are standardised with the training mean and SD; the penalty (relative to trace(G)/p) is chosen from
{0.01, 0.1, 1, 10} by inner 5-fold cross-validation on the training trials. Outputs are calibrated linearly
on the training trials.
"""
import numpy as np

from decoding.kalman import calibrate

GRID = [1e-2, 1e-1, 1e0, 1e1]


def ridge_fit(X, U, lam_rel):
    """Returns (mu, W', um) with the standardisation folded into W', so that (X - mu) @ W' + um predicts U."""
    mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1.0
    Xc = (X - mu) / sd; um = U.mean(0); G = Xc.T @ Xc
    W = np.linalg.solve(G + lam_rel * np.trace(G) / G.shape[0] * np.eye(G.shape[0]), Xc.T @ (U - um))
    return mu, W / sd[:, None], um


def inner_lambda(X, U):
    n = len(U); f = np.array_split(np.arange(n), 5); best, bl = np.inf, GRID[0]
    for lam in GRID:
        e = 0.0
        for te in f:
            tr = np.setdiff1d(np.arange(n), te)
            mu, W, um = ridge_fit(X[tr], U[tr], lam)
            e += ((X[te] - mu) @ W + um - U[te]).__pow__(2).sum()
        if e < best:
            best, bl = e, lam
    return bl


def ridge_fit_apply(Xi, Ui, Xj):
    """Fit (inner-CV penalty) and calibrate on (Xi, Ui); decode Xj with the fixed decoder."""
    lam = inner_lambda(Xi, Ui); mu, W, um = ridge_fit(Xi, Ui, lam)
    return calibrate((Xi - mu) @ W + um, Ui, (Xj - mu) @ W + um)


def ridge_cv(X, U, folds):
    """Cross-validated decoded directions (trials x 2); X: trials x features (window averages)."""
    D = np.full_like(U, np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(len(U)), te)
        D[te] = ridge_fit_apply(X[tr], U[tr], X[te])
    return D

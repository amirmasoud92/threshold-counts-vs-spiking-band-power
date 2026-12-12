"""Steady-state Kalman filter decoding the two-dimensional intended direction.

State u_t: intended direction, u_t = 0.98 u_{t-1} + w_t, W = (1 - 0.98^2) I. Observation x_t = H u_t + b + q_t,
fitted by least squares on the training trials' decoding-window bins (Wu et al. 2006); the observation-noise
covariance Q is regularised by adding 0.1 x trace(Q)/p to its diagonal. The filter runs over 10-ms bins from
trial onset; its output is averaged over the decoding window and calibrated linearly on the training trials.
"""
import numpy as np

A_KF = 0.98


def calibrate(Ptr, Utr, Pte):
    """Linear calibration fitted on training trials (P = c0 + U C), inverted on test outputs."""
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(Utr)), Utr]), Ptr, rcond=None)
    return (Pte - coef[0]) @ np.linalg.pinv(coef[1:])


def kalman_fit(Xb, U, ws):
    """Xb: trials x bins x features (bins from trial start); U: trials x 2; ws: decoding-window slice.
    Returns H, b and the steady-state gain K."""
    n, L, p = Xb.shape
    Xtr = Xb[:, ws].reshape(-1, p); Utr = np.repeat(U, ws.stop - ws.start, axis=0)
    Z = np.column_stack([Utr, np.ones(len(Utr))])
    C = np.linalg.lstsq(Z, Xtr, rcond=None)[0]; H, b = C[:2].T, C[2]
    R = Xtr - Z @ C; Q = R.T @ R / len(R); Q += 0.1 * np.trace(Q) / p * np.eye(p)
    Qi = np.linalg.inv(Q); HQH = H.T @ Qi @ H
    W = (1 - A_KF ** 2) * np.eye(2); P = np.eye(2)
    for _ in range(300):
        P = np.linalg.inv(np.linalg.inv(A_KF ** 2 * P + W) + HQH)
    return H, b, P @ H.T @ Qi  # steady-state gain (posterior form), 2 x p


def kalman_run(Xb, model, ws):
    """Filter from trial start; mean of the state over the decoding window."""
    H, b, K = model; n = Xb.shape[0]
    u = np.zeros((n, 2)); acc = np.zeros((n, 2))
    for t in range(ws.stop):
        up = A_KF * u; u = up + (Xb[:, t] - b - up @ H.T) @ K.T
        if t >= ws.start:
            acc += u
    return acc / (ws.stop - ws.start)


def kalman_fit_apply(Xi, Ui, Xj, ws):
    """Fit and calibrate on (Xi, Ui); decode Xj with the fixed decoder."""
    m = kalman_fit(Xi, Ui, ws)
    return calibrate(kalman_run(Xi, m, ws), Ui, kalman_run(Xj, m, ws))


def kalman_cv(Xb, U, folds, ws):
    """Cross-validated decoded directions (trials x 2)."""
    n = len(U); D = np.full((n, 2), np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        m = kalman_fit(Xb[tr], U[tr], ws)
        Dm = kalman_run(Xb, m, ws)
        D[te] = calibrate(Dm[tr], U[tr], Dm[te])
    return D

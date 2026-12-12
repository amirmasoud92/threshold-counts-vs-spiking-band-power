"""Within-session decoding of one BrainGate session: every feature set with every decoder, per array.

Cross-validation over ten folds of contiguous task blocks. Kalman filter on the 10-ms bins from trial onset;
ridge regression and the fixed MLP on window averages.
"""
import numpy as np
import scipy.io as sio

from decoding.kalman import kalman_cv
from decoding.networks import fixed_mlp_cv
from decoding.ridge import ridge_cv
from feature_extraction.braingate_features import FEATURE_SETS, array_features, normalised_features, set_tensor
from preprocessing.braingate_sessions import session_trials
from statistical_analysis.performance import ang_err, dsnr


def decode_session(path, release_utils, rt_steps):
    """Rows of dSNR and angular error per array, feature set and decoder (empty if < 150 trials)."""
    d = sio.loadmat(path, simplify_cells=True)
    S = session_trials(d, release_utils, rt_steps)
    if S is None:
        return []
    Lo, folds, bidx, ws = S["label"], S["folds"], S["bin_index"], S["window"]
    base = {k: S[k] for k in ["session_id", "participant_id", "day", "n_trials"]}
    el = d["electrodes"]
    rows = []
    for a in sorted(set(np.asarray(el["array"]).astype(str))):
        ch = release_utils.array_channel_indices(el, a)
        z, act = normalised_features(array_features(d, ch), bidx, ws)
        for sname, ks in FEATURE_SETS.items():
            Xb = set_tensor(z, act, ks, bidx)
            if Xb is None:
                continue
            Xw = Xb[:, ws].mean(1)
            for dec, D in [("ridge", ridge_cv(Xw, Lo, folds)), ("kalman", kalman_cv(Xb, Lo, folds, ws)),
                           ("mlp", fixed_mlp_cv(Xw, Lo, folds))]:
                md, f45 = ang_err(Lo, D)
                rows.append(dict(base, array=a, set=sname, decoder=dec, n_feat=Xb.shape[2],
                                 dsnr=dsnr(Lo, D), ang_med_deg=md, frac_45=f45))
    return rows


def kalman_subsampled(X, U, fold_pairs, ws):
    """Kalman filter fitted on sub-sampled training trials only (training-size control)."""
    n = len(U); D = np.full((n, 2), np.nan)
    for te, tr in fold_pairs:
        idx = np.r_[tr, te]
        Dk = kalman_cv(X[idx].astype(np.float64), U[idx], [np.arange(len(tr), len(idx))], ws)
        D[te] = Dk[len(tr):]
    return D


def ridge_subsampled(X, U, fold_pairs, ws):
    """Ridge regression fitted on sub-sampled training trials only (training-size control)."""
    n = len(U); D = np.full((n, 2), np.nan)
    Xw = X[:, ws].mean(1)
    for te, tr in fold_pairs:
        idx = np.r_[tr, te]
        D[te] = ridge_cv(Xw[idx], U[idx], [np.arange(len(tr), len(idx))])[len(tr):]
    return D

"""Reach-direction decoding of monkey Indy under each added-noise condition.

Ten contiguous folds of reaches. Counts: causal_z; power features: causal_z of the logarithm. Count channels
active in the window on >= 5% of reaches and power channels with non-zero variance are used. Sets: -4.5 sigma
count; two counts; SBP (250-5000 Hz mean square); narrow-band SBP (300-1000 Hz mean |x|); 250-3000 Hz power.
Decoders: steady-state Kalman filter and ridge regression.
"""
import numpy as np

from decoding.kalman import kalman_cv
from decoding.ridge import ridge_cv
from preprocessing.macaque_reaches import WIN, reaches
from preprocessing.normalisation import active_counts, active_power, causal_z
from statistical_analysis.performance import dsnr

CONDS = ["white0", "white2", "white4", "white6", "white8", "white12", "white16", "white24", "pink4", "pink8"]
POWER = [("ms", "SBP_log"), ("sbp300", "SBP300_log"), ("sbp250_3000", "SBP250_3000_log")]


def log_z(v):
    v = v.astype(float); pos = v[v > 0]; fl = np.percentile(pos, 0.1) if pos.size else 1e-12
    return causal_z(np.log(np.maximum(v, fl)))


def decode_noise_conditions(z, session_id):
    """`z`: features of `preprocessing.raw_front_end.indy_noise_features` plus behaviour (tb, t_beh, cursor, target)."""
    b0, U, _, rt = reaches(z)
    n = len(U); folds = np.array_split(np.arange(n), 10)
    ws = slice(rt, rt + WIN); bidx = b0[:, None] + np.arange(rt + WIN)[None]
    rows = []

    def decode(name, cond, Xb):
        if Xb.shape[2] < 3:
            return
        for dec in ("kalman", "ridge"):
            D = kalman_cv(Xb, U, folds, ws) if dec == "kalman" else ridge_cv(Xb[:, ws].mean(1), U, folds)
            rows.append(dict(session_id=session_id, n_reaches=n, condition=cond, set=name, decoder=dec,
                             n_feat=Xb.shape[2], dsnr=dsnr(U, D)))

    for c in CONDS:
        t45, t3 = z[f"{c}_tx45"].astype(float), z[f"{c}_tx3"].astype(float); sub = t3 - t45
        a45, asub = active_counts(t45, bidx, ws), active_counts(sub, bidx, ws)
        z45, zsub = causal_z(t45), causal_z(sub)
        decode("tx4.5", c, z45[bidx][:, :, a45])
        decode("tx4.5+SUB", c, np.concatenate([z45[bidx][:, :, a45], zsub[bidx][:, :, asub]], 2))
        for key, name in POWER:
            v = z[f"{c}_{key}"]
            decode(name, c, log_z(v)[bidx][:, :, active_power(v, bidx, ws)])
    return rows

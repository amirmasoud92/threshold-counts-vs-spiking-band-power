"""Comparison of decoders: network competence, seed spread and learning curves.

Competence: a network is competent if its participant-median dSNR is >= 0.95 x ridge on both feature sets in at
least 5 of 7 participants. Learning curve: per participant, slope of log(two counts / SBP_log) on log2(fraction of
training trials) (25%, 50%, 100%); mean over participants with a 95% t interval.
"""
import numpy as np
from scipy import stats

SETS = ["SBP_log", "tx4.5+SUB"]


def participant_medians(D):
    """D: rows (participant_id, decoder, set, dsnr). Columns (set, decoder)."""
    return D.groupby(["participant_id", "decoder", "set"]).dsnr.median().unstack(["set"]).unstack("decoder")


def competence(pm, net, reference="ridge", factor=0.95, min_participants=5):
    ok = {p: all(pm.loc[p, (s, net)] >= factor * pm.loc[p, (s, reference)] for s in SETS) for p in pm.index}
    return ok, sum(ok.values()) >= min_participants


def ratio_by_seed(G):
    """G: GRU rows at the full training set with a seed column. Participant medians of two counts / SBP_log per seed,
    and the spread (max - min) over single seeds."""
    W = G.pivot_table(index=["participant_id", "session_id", "array", "seed"], columns="set", values="dsnr").reset_index()
    W["r"] = W["tx4.5+SUB"] / W.SBP_log
    pm = W.groupby(["participant_id", "seed"]).r.median().unstack("seed")
    single = pm[[c for c in pm.columns if c in list("01234")]]
    return pm, single.max(1) - single.min(1)


def learning_curve(P, decoder):
    """P: rows (participant_id, decoder, frac, r). Per-participant slopes and their mean with a 95% t interval."""
    sl = []
    for _, g in P[P.decoder == decoder].groupby("participant_id"):
        pmf = g.groupby("frac").r.median()
        if len(pmf) == 3:
            sl.append(np.polyfit(np.log2(pmf.index.values), np.log(pmf.values), 1)[0])
    v = np.asarray(sl, float); m = len(v)
    lo, hi = stats.t.interval(0.95, m - 1, loc=v.mean(), scale=v.std(ddof=1) / np.sqrt(m))
    return v, v.mean(), lo, hi

"""Cross-day retention summaries.

Retention = cross-day dSNR / within-day dSNR of the test day; test days with within-day dSNR <= 0.5 are excluded.
Gaps are binned into 1-3, 4-10, 11-30, 31-90, 91-180 and 181-365 days. Summaries are medians over participants of
participant medians. Contrasts between feature sets: mean over participants with a participant bootstrap 95%
interval (4000 resamples).
"""
import numpy as np
import pandas as pd

EDGES = [0, 3, 10, 30, 90, 180, 365]
LABELS = ["1-3", "4-10", "11-30", "31-90", "91-180", "181-365"]


def prepare(D, min_within=0.5):
    """D: rows of `decoding.cross_day.array_pairs` (gap, mode, set, participant_id, dsnr_cross, dsnr_within)."""
    D = D[D.dsnr_within > min_within].copy()
    D["ret"] = D.dsnr_cross / D.dsnr_within
    D["gapbin"] = pd.cut(D.gap, EDGES, labels=LABELS)
    return D


def participant_medians(D, q="ret"):
    return D.groupby(["mode", "set", "gapbin", "participant_id"], observed=True)[q].median()


def summary_table(D, q="ret"):
    """Median over participants of participant medians, by mode, set and gap bin."""
    return participant_medians(D, q).groupby(["mode", "set", "gapbin"], observed=True).median().unstack("gapbin")


def bootstrap_mean(v, rng, B=4000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((v > 0).sum()), len(v)


def contrasts(D, rng, q="ret", a="tx4.5+SUB", b="SBP_log"):
    """Per mode and gap bin: retention difference a - b (q='ret') or cross-day dSNR ratio a / b - 1
    (q='dsnr_cross'), from participant medians."""
    pm = participant_medians(D, q).unstack("set")
    rows = []
    for mode in ["frozen", "renorm60", "causal"]:
        for gb, g in pm.loc[mode].groupby(level="gapbin", observed=True):
            v = g[a] - g[b] if q == "ret" else g[a] / g[b] - 1
            m, lo, hi, k, n = bootstrap_mean(v, rng)
            rows.append(dict(mode=mode, gapbin=gb, mean=m, lo=lo, hi=hi, n_pos=k, n=n))
    return pd.DataFrame(rows)

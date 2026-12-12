"""Participant endpoints, moving-block bootstrap intervals and the +-5% equivalence verdict.

Endpoint of a participant: median over array-sessions of dSNR(feature set) / dSNR(SBP). 90% interval from a
moving-block bootstrap over sessions ordered in time (Kuensch 1989): blocks of ceil(n^(1/3)) consecutive
sessions (ceil(n^(1/2)) as a sensitivity check), both arrays of a session kept together, 2000 resamples,
percentile interval. Equivalent: interval inside [0.95, 1.05]; different: entirely outside; else inconclusive.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats

MARGIN = (0.95, 1.05)


def verdict(lo, hi):
    if MARGIN[0] <= lo and hi <= MARGIN[1]:
        return "equivalent"
    if hi < MARGIN[0] or lo > MARGIN[1]:
        return "different"
    return "inconclusive"


def statistic(a, b, kind="median_ratio"):
    """Endpoint statistics: median of ratios (primary), ratio of means, or difference in SBP units (+1)."""
    if kind == "median_ratio":
        return np.median(a / b)
    if kind == "ratio_of_means":
        return a.mean() / b.mean()
    if kind == "diff_sbp_units":
        return 1 + np.median(a - b) / np.median(b)
    raise ValueError(kind)


def moving_block_interval(a, b, session_id, order_key, rng, kind="median_ratio", rule="cbrt", B=2000, level=90):
    """a, b: dSNR of the two sets per array-session; session_id and order_key (implant day) per array-session."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
    a, b, sid, day = a[ok], b[ok], np.asarray(session_id)[ok], np.asarray(order_key)[ok]
    order = pd.DataFrame(dict(s=sid, d=day)).drop_duplicates("s").sort_values("d").s.values
    n = len(order)
    blen = math.ceil(n ** (1 / 3)) if rule == "cbrt" else math.ceil(n ** 0.5)
    rows_of = [np.flatnonzero(sid == s) for s in order]
    nblk = math.ceil(n / blen)
    vals = []
    for _ in range(B):
        starts = rng.integers(0, n - blen + 1, nblk)
        pick = np.concatenate([np.arange(s, s + blen) for s in starts])[:n]
        ix = np.concatenate([rows_of[i] for i in pick])
        vals.append(statistic(a[ix], b[ix], kind))
    q = (100 - level) / 2
    return statistic(a, b, kind), *np.percentile(vals, [q, 100 - q])


def iid_interval(a, b, rng, kind="median_ratio", B=2000, level=90):
    """Bootstrap over array-sessions (no blocks)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
    a, b = a[ok], b[ok]
    vals = [statistic(a[ix], b[ix], kind) for ix in rng.integers(0, len(a), (B, len(a)))]
    q = (100 - level) / 2
    return statistic(a, b, kind), *np.percentile(vals, [q, 100 - q])


def geometric_mean_interval(endpoints, level=0.95):
    """Geometric mean of participant endpoints with a t interval on the log scale."""
    lr = np.log(np.asarray(endpoints, float)); m = len(lr)
    lo, hi = stats.t.interval(level, m - 1, loc=lr.mean(), scale=lr.std(ddof=1) / np.sqrt(m))
    return float(np.exp(lr.mean())), float(np.exp(lo)), float(np.exp(hi))


def sign_test(values, reference=1.0):
    """Number of participants above the reference and the exact two-sided sign-test p value."""
    v = np.asarray(values, float); k = int((v > reference).sum())
    return k, len(v), stats.binomtest(k, len(v), 0.5).pvalue

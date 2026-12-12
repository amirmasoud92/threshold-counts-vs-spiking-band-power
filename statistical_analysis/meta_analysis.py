"""Population inference over participants.

Random-effects meta-analysis of participant log endpoints: DerSimonian-Laird between-participant variance
(DerSimonian & Laird 1986), Hartung-Knapp interval (Hartung & Knapp 2001) and a prediction interval for a new
participant (t with k - 2 df). Standard errors are taken from each participant's 90% moving-block interval.
Prevalence of equivalence: Bayesian prevalence (Ince et al. 2021) from k of n participants passing a
within-participant test at alpha = 0.05.
"""
import math

import numpy as np
from scipy import stats


def se_from_interval(lo, hi, level=0.90):
    """Log-scale standard error implied by a percentile interval of a ratio."""
    return (np.log(hi) - np.log(lo)) / (2 * stats.norm.ppf(0.5 + level / 2))


def random_effects(y, se, level=0.90):
    """y: participant log endpoints; se: their standard errors. Returns pooled ratio, its interval, tau,
    I^2 and the prediction interval (all on the ratio scale except tau and I^2)."""
    y, se = np.asarray(y, float), np.asarray(se, float)
    w = 1 / se ** 2; k = len(y)
    mu_fe = (w * y).sum() / w.sum(); Q = (w * (y - mu_fe) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2); mu = (ws * y).sum() / ws.sum()
    se_hk = math.sqrt((ws * (y - mu) ** 2).sum() / ((k - 1) * ws.sum()))
    q = 0.5 + level / 2
    t1 = stats.t.ppf(q, k - 1); t2 = stats.t.ppf(q, k - 2)
    pi_sd = math.sqrt(tau2 + se_hk ** 2)
    return dict(pooled=math.exp(mu), lo=math.exp(mu - t1 * se_hk), hi=math.exp(mu + t1 * se_hk), tau=math.sqrt(tau2),
                i2=max(0, (Q - (k - 1)) / Q), pi_lo=math.exp(mu - t2 * pi_sd), pi_hi=math.exp(mu + t2 * pi_sd))


def prevalence(k, n, alpha=0.05):
    """Maximum a posteriori prevalence and its 95% lower credible bound (uniform prior)."""
    g = np.linspace(0, 1, 10001)
    th = g + alpha * (1 - g)
    post = stats.binom.pmf(k, n, th); post /= post.sum()
    cdf = np.cumsum(post)
    return g[np.argmax(post)], g[np.searchsorted(cdf, 0.05)]

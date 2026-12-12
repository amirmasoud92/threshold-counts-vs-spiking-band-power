"""Fig. 1c: one electrode of the macaque recording, 60 ms, with the -3 and -4.5 sigma thresholds, the crossings
and the per-bin SBP and counts."""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

TOL_SUB = 3  # samples


def only3(c3, c45, tol=TOL_SUB):
    """-3 sigma crossings that are not the same downstroke as a -4.5 sigma crossing."""
    return np.array([i for i in c3 if not np.any(np.abs(c45 - i) <= tol)], int)


S.setup()
tr = pd.read_csv(os.path.join(HERE, "trace.csv"))
cx = pd.read_csv(os.path.join(HERE, "crossings.csv"), dtype={"threshold": str})
bins = pd.read_csv(os.path.join(HERE, "bins.csv"))
par = pd.read_csv(os.path.join(HERE, "parameters.csv")).iloc[0]
t, y, sd, fs = tr.time_ms.values, tr.voltage_uv.values, float(par.sigma_uv), float(par.fs_hz)
c45 = cx[cx.threshold == "-4.5"]["sample"].values
sub = only3(cx[cx.threshold == "-3"]["sample"].values, c45)

fig = S.figure_mm(80, 58)
S.title(fig, "One electrode, 60 ms", 2, 1.6)
c = S.ax_mm(fig, 8, 7, 60, 28)
for k in range(7):
    c.axvline(10 * k, color=S.LIGHT, lw=0.5, zorder=0)
c.plot(t, y, color=S.INK, lw=0.55, zorder=3)
for k, col in [(3, S.TX3), (4.5, S.TWO)]:
    c.axhline(-k * sd, color=col, lw=0.8, ls=(0, (3, 2)), zorder=2)
    c.text(60.8, -k * sd, f"−{k:g}σ", fontsize=S.FS, color=col if k == 4.5 else "#b86a2c", va="center", ha="left")
ymk = y.min() - 1.3 * sd
c.plot(c45 / fs * 1000, np.full(len(c45), ymk), "v", ms=4, color=S.TWO, mew=0, zorder=4)
c.plot(sub / fs * 1000, np.full(len(sub), ymk), "v", ms=4, mfc="white", mec=S.TWO, mew=0.8, zorder=4)
c.set_xlim(0, 60); c.set_ylim(y.min() - 2.3 * sd, max(y.max(), 50) + 0.6 * sd); c.axis("off")
c.plot([-1.2, -1.2], [y.max() - 50, y.max()], color=S.INK, lw=0.8, solid_capstyle="butt", clip_on=False)
c.text(-2.0, y.max() - 25, "50 µV", rotation=90, ha="right", va="center", fontsize=S.FS, color=S.INK2)

r = S.ax_mm(fig, 8, 37, 60, 17)
r.set_xlim(0, 60); r.set_ylim(0, 17); r.axis("off")
lg = np.log10(bins.sbp_uv2.values)
lo, hi = 1.5, 3.5
for k in range(6):
    h = (lg[k] - lo) / (hi - lo) * 7
    r.add_patch(Rectangle((10 * k + 2.2, 10), 5.6, h, fc=S.SBP, ec="none"))
    toks = ["tx45"] * int(bins.count_tx45[k]) + ["sub"] * int(bins.count_sub[k])
    for q, tk in enumerate(toks):
        xq = 10 * k + 5 - (len(toks) - 1) * 1.6 + 3.2 * q
        r.add_patch(Rectangle((xq - 1.1, 3.2), 2.2, 3.4, fc="white" if tk == "sub" else S.TWO, ec=S.TWO, lw=0.8))
    if not toks:
        r.text(10 * k + 5, 4.9, "0", ha="center", va="center", fontsize=S.FS, color=S.INK2)
r.text(60.8, 13.5, "SBP", ha="left", va="center", fontsize=7.5, color=S.SBP, fontweight="bold")
r.text(60.8, 4.9, "Counts", ha="left", va="center", fontsize=7.5, color=S.TWO, fontweight="bold")
r.plot([50, 60], [0.6, 0.6], color=S.INK, lw=0.8, solid_capstyle="butt")
r.text(55, 0.0, "10 ms", ha="center", va="top", fontsize=S.FS, color=S.INK2)
lx = 0.5
for lab, filled in [("−4.5σ crossing", True), ("−3σ only", False)]:
    r.add_patch(Rectangle((lx, -2.7), 2.2, 3.0, fc=S.TWO if filled else "white", ec=S.TWO, lw=0.8, clip_on=False))
    r.text(lx + 3.3, -1.2, lab, fontsize=S.FS, color=S.INK2, va="center", clip_on=False)
    lx += 22
S.save(fig, HERE)

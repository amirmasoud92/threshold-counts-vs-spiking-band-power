"""Fig. 3c: GRU two counts / SBP (participant medians; three-seed ensemble) against the share of training trials;
T6 highlighted, median over participants in colour."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
L = pd.read_csv(os.path.join(HERE, "learning_curve.csv"), index_col=0)
cols = ["train_25pct", "train_50pct", "train_100pct"]
fx = [25, 50, 100]

fig = S.figure_mm(52, 64)
S.title(fig, "No detectable trend with training size")
c = S.ax_mm(fig, 14, 9, 34, 43)
S.band(c, 0.95, 1.05); S.refline(c, 1.0)
for p in L.index:
    hl = p == "T6"
    c.plot(fx, L.loc[p, cols].values, color=S.INK2 if hl else S.GREY, lw=0.9 if hl else 0.8,
           marker="o", ms=2.6, mew=0, zorder=2 if hl else 1)
    if hl:
        c.text(108, L.loc[p, cols[-1]], p, fontsize=S.FS, color=S.INK2, va="center", ha="left")
c.plot(fx, [float(np.median(L[k])) for k in cols], color=S.TWO, lw=1.6, marker="o", ms=5, mec="white", mew=0.8, zorder=3)
c.set_xscale("log", base=2); c.set_xticks(fx); c.set_xticklabels(["25", "50", "100"])
c.minorticks_off()
c.set_xlim(20, 135); c.set_ylim(0.75, 1.07)
c.set_xlabel("GRU training trials (%)")
S.outward(c)
S.save(fig, HERE)

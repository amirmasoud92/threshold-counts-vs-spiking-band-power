"""Fig. 2a: Kalman dSNR of the single counts and the two-count set relative to SBP, per participant (grey) and
geometric mean with 95% t interval (held-out sessions)."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
P = pd.read_csv(os.path.join(HERE, "participants.csv"), index_col=0)
G = pd.read_csv(os.path.join(HERE, "geometric_mean.csv"), index_col=0)
sets = ["tx4.5", "tx3", "tx4.5+SUB"]

fig = S.figure_mm(58, 73)
S.title(fig, "Neither single count matches SBP")
a = S.ax_mm(fig, 13, 10, 42, 49)
S.band(a, 0.95, 1.05); S.refline(a, 1.0)
x = np.arange(4)
for _, row in P[sets].iterrows():
    a.plot(x, list(row.values) + [1.0], color=S.LIGHT, lw=0.8, zorder=1)
cols = [S.TX45, S.TX3, S.TWO, S.SBP]
mean = [G.loc[s, "geometric_mean"] for s in sets] + [1.0]
a.plot(x, mean, color=S.INK, lw=1.3, zorder=2)
for i, s in enumerate(sets):
    a.plot([i, i], [G.loc[s, "lo"], G.loc[s, "hi"]], color=S.INK, lw=0.9, zorder=2, solid_capstyle="butt")
for i in range(4):
    a.plot(i, mean[i], "o", ms=6.5, color=cols[i], mec=S.TX45_EDGE if i == 0 else "white", mew=0.8, zorder=3)
a.set_xticks(x); a.set_xticklabels(["−4.5σ\ncount", "−3σ\ncount", "Two\ncounts", "SBP"])
a.set_xlim(-0.35, 3.35); a.set_ylim(0.45, 1.1)
a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
a.set_ylabel("Kalman dSNR relative to SBP")
S.outward(a)
a.text(0.1, 0.52, "T6", fontsize=S.FS, color=S.INK2, va="center")
S.save(fig, HERE)

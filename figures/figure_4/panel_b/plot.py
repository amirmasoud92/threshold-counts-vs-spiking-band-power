"""Fig. 4b: change of the two-count / SBP ratio per year since implant (within-array slope, %) per participant, and
the mean over participants with its participant-bootstrap 95% interval."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
SL = pd.read_csv(os.path.join(HERE, "slopes.csv"))
mean = pd.read_csv(os.path.join(HERE, "mean.csv")).iloc[0]
pp = 100 * (np.exp(SL.slope_per_year.values) - 1)
order = np.argsort(pp)

fig = S.figure_mm(60, 56)
S.title(fig, "Negative in 7 of 7 participants")
b = S.ax_mm(fig, 12, 8, 44, 38)
S.refline(b, 0.0, axis="x")
for i, k in enumerate(order):
    b.plot(pp[k], i + 1.5, "o", ms=4.2, color=S.TWO, mec="white", mew=0.6)
b.plot([mean.lo, mean.hi], [0, 0], color=S.INK, lw=2.0, solid_capstyle="butt")
b.plot(mean.change_pct_per_year, 0, "D", ms=5, color=S.INK, mec="white", mew=0.8)
b.set_yticks([0] + [i + 1.5 for i in range(len(order))]); b.set_yticklabels(["Mean"] + [SL.participant[k] for k in order])
b.get_yticklabels()[0].set_fontweight("bold"); b.get_yticklabels()[0].set_color(S.INK)
b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False)
b.set_xlim(-8.5, 1.0); b.set_ylim(-0.8, 8.2); b.set_xticks([-8, -6, -4, -2, 0])
b.set_xlabel("Change per year (%)")
S.outward(b, which=("bottom",))
S.save(fig, HERE)

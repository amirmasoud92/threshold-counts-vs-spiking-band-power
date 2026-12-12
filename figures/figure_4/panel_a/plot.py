"""Fig. 4a: log(two counts / SBP) of Kalman dSNR against years since implant, one point per array-session; lines are
the participant's within-array slope drawn through the mean of each array with at least five sessions (T6 bold)."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
M = pd.read_csv(os.path.join(HERE, "array_sessions.csv"))
slopes = pd.read_csv(os.path.join(HERE, "slopes.csv")).set_index("participant").slope_per_year

fig = S.figure_mm(116, 56)
S.title(fig, "Ratio declines within arrays")
a = S.ax_mm(fig, 14, 8, 98, 38)
S.refline(a, 0.0)
for _, g in M.groupby(["participant", "array"]):
    a.plot(g.years, g.log_ratio, "o", ms=1.6, color=S.GREY, alpha=0.45, mew=0, zorder=1, rasterized=True)
for (p, _), g in M.groupby(["participant", "array"]):
    if len(g) < 5:
        continue
    xm, ym = g.years.mean(), g.log_ratio.mean()
    xx = np.array([g.years.min(), g.years.max()])
    hl = p == "T6"
    ln, = a.plot(xx, ym + slopes[p] * (xx - xm), color=S.TWO, lw=2.0 if hl else 1.0, alpha=1.0 if hl else 0.6,
                 zorder=4 if hl else 3, solid_capstyle="round")
    if hl:
        a.text(xx[1] + 0.1, ln.get_ydata()[1], "T6", fontsize=S.FS, color=S.INK, fontweight="bold", va="center", ha="left")
a.set_xlim(0, 7.5); a.set_ylim(np.log(0.55), np.log(1.35))
yt = [0.6, 0.8, 1.0, 1.2]
a.set_yticks(np.log(yt)); a.set_yticklabels([f"{v:.1f}" for v in yt])
a.set_xlabel("Years since implant"); a.set_ylabel("Two counts / SBP")
S.outward(a)
S.save(fig, HERE)

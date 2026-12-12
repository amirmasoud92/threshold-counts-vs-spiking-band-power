"""Fig. 5c: amplifier power needed by the two-count front end relative to an SBP front end (250-5000 Hz, 95% band;
300-1000 Hz, 95% interval dotted) against the original amplifier noise n0."""
import os
import sys

import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
P = pd.read_csv(os.path.join(HERE, "power_ratio.csv"))
w = P[P.feature == "SBP_250_5000"].sort_values("n0_uv")
n = P[P.feature == "SBP_300_1000"].sort_values("n0_uv")

fig = S.figure_mm(44, 59)
S.title(fig, "Counts need more amplifier\npower at each $n_0$ shown")
c = S.ax_mm(fig, 11, 10, 30, 35)
S.refline(c, 1.0)
c.fill_between(w.n0_uv, w.lo, w.hi, color=S.SBP, alpha=0.20, lw=0, zorder=1)
for k in ("lo", "hi"):
    c.plot(n.n0_uv, n[k], color=S.SBP_300, lw=0.7, ls=S.DOT, zorder=1)
c.plot(w.n0_uv, w.ratio, color=S.SBP, lw=1.4, marker="o", ms=3.6, mec="white", mew=0.6, zorder=3)
c.plot(n.n0_uv, n.ratio, color=S.SBP_300, lw=1.2, ls=S.DASH, marker="o", ms=3.4, mfc="white", mec=S.SBP_300, mew=0.8, zorder=4)
c.set_xlim(-0.3, 5.3); c.set_ylim(0, 6); c.set_xticks([0, 1, 2, 3, 4, 5]); c.set_yticks([0, 2, 4, 6])
c.set_xlabel("Original amplifier\nnoise $n_0$ (µV)"); c.set_ylabel("Amplifier power,\ntwo counts / feature", linespacing=1.0)
hc = [Line2D([], [], color=S.SBP, lw=1.4, marker="o", ms=3.6, mec="white", mew=0.6, label="SBP"),
      Line2D([], [], color=S.SBP_300, lw=1.2, ls=S.DASH, marker="o", ms=3.4, mfc="white", mec=S.SBP_300, mew=0.8,
             label="Narrow-band SBP")]
c.legend(handles=hc, loc="upper right", fontsize=S.FS, handlelength=2.0, borderaxespad=0.0, labelspacing=0.3, handletextpad=0.5)
S.outward(c)
S.save(fig, HERE)

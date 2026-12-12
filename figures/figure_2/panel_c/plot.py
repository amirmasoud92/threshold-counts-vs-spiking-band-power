"""Fig. 2c: electrode scaling of Kalman dSNR (relative to SBP on all usable electrodes; participant medians) for T5
(dashed) and T6 (solid), and the two-count deficit in SBP electrodes per participant with the +-5% margin."""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
C = pd.read_csv(os.path.join(HERE, "scaling_curves.csv"))
D = pd.read_csv(os.path.join(HERE, "deficits.csv"))
margin = float(pd.read_csv(os.path.join(HERE, "margin.csv")).margin_electrodes.iloc[0])
pids = D.participant.tolist()


def curve(p, s):
    g = C[(C.participant == p) & (C.set == s)].sort_values("electrodes")
    return g.electrodes.values, g.relative_dsnr.values


fig = S.figure_mm(58, 73)
S.title(fig, "Deficit in SBP electrodes")
c = S.ax_mm(fig, 17, 10, 38, 25)
PSTY = {"T5": (0, (3.0, 1.6)), "T6": "-"}
for p in ["T5", "T6"]:
    for s, col in [("SBP_log", S.SBP), ("tx4.5+SUB", S.TWO)]:
        c.plot(*curve(p, s), color=col, lw=1.2, ls=PSTY[p])
c.legend(handles=[Line2D([], [], color=S.INK2, lw=1.2, ls=PSTY[p], label=p) for p in ["T5", "T6"]], loc="lower right",
         fontsize=S.FS, handlelength=2.2, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.1)
Nk, ys = curve("T6", "SBP_log")
target = curve("T6", "tx4.5+SUB")[1][-1]
n_eq = np.interp(target, ys, Nk)
c.annotate("", xy=(n_eq, target), xytext=(96, target), arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=0.7, mutation_scale=6))
c.set_xlim(0, 100); c.set_ylim(0, 1.08); c.set_xticks([0, 32, 64, 96]); c.set_yticks([0, 0.5, 1.0])
c.set_xlabel("Electrodes", labelpad=1.5); c.set_ylabel("dSNR relative to\nSBP, all electrodes", linespacing=1.0)
c.text(4, 1.0, "SBP", color=S.SBP, fontsize=S.FS, fontweight="bold", va="center")
c.text(4, 0.86, "Two counts", color=S.TWO, fontsize=S.FS, fontweight="bold", va="center")
S.outward(c)

d = S.ax_mm(fig, 17, 45, 38, 14)
bars = d.bar(np.arange(len(pids)), D.deficit_electrodes.values, 0.62, color=S.TWO)
S.refline(d, margin, ls=(0, (2, 1.5)), color=S.INK2)
d.text(6.6, 16.5, "±5% margin", fontsize=S.FS, color=S.INK2, ha="right", va="bottom")
i8 = pids.index("T8")
d.text(i8, 0.9, f"{bars[i8].get_height():.0f}", ha="center", va="bottom", fontsize=S.FS, color=S.INK2)
d.set_xticks(np.arange(len(pids))); d.set_xticklabels(pids, fontsize=S.FS)
d.set_ylim(0, 38); d.set_yticks([0, 15, 30]); d.set_ylabel("Deficit\n(electrodes)", linespacing=1.0)
d.tick_params(axis="x", length=0)
S.outward(d, which=("left",))
S.save(fig, HERE)

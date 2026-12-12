"""Fig. 4d: retention difference two counts - SBP (mean over participants of participant medians; participant
bootstrap 95% interval) by days between training and test, for frozen, once-renormalised (first 60 s of the test
day) and continuous causal normalisation."""
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
C = pd.read_csv(os.path.join(HERE, "retention_difference.csv"))
bins = ["1-3", "4-10", "11-30", "31-90", "91-180", "181-365"]

fig = S.figure_mm(96, 56)
S.title(fig, "Differ only under continuous normalisation (1–180 days)")
d = S.ax_mm(fig, 14, 8, 78, 33)
S.outward(d)
S.refline(d, 0.0)
x = np.arange(len(bins))
styles = [("frozen", "Frozen", S.GREY, "o", "white", -0.2), ("renorm60", "Once-renormalised (60 s)", S.INK2, "s", "white", 0.0),
          ("causal", "Continuous", S.INK, "o", S.INK, 0.2)]
for mode, lab, col, mk, fc, off in styles:
    v = C[C.normalisation == mode].set_index("gap_days").loc[bins]
    d.plot(x + off, v.difference, color=col, lw=0.8, zorder=1)
    d.vlines(x + off, v.lo, v.hi, color=col, lw=1.0, zorder=1)
    d.plot(x + off, v.difference, mk, ms=4.2, mfc=fc, mec=col, mew=0.9, zorder=2)
d.set_xticks(x); d.set_xticklabels([b.replace("-", "–") for b in bins], fontsize=S.FS, rotation=30, ha="right",
                                    rotation_mode="anchor")
d.set_xlim(-0.45, 5.45); d.set_ylim(-0.11, 0.092); d.set_yticks([-0.1, -0.05, 0, 0.05])
d.set_xlabel("Days between training and test"); d.set_ylabel("Retention, two counts − SBP")
d.text(5.4, 0.091, "counts retain more", fontsize=S.FS, color=S.INK2, ha="right", va="top", style="italic")
d.text(5.4, -0.108, "SBP retains more", fontsize=S.FS, color=S.INK2, ha="right", va="bottom", style="italic")
h = [Line2D([], [], color=col, marker=mk, mfc=fc, mec=col, ms=4.2, lw=0.8, label=lab) for _, lab, col, mk, fc, _ in styles]
d.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=S.FS, handlelength=1.6,
         columnspacing=1.2, borderaxespad=0.1)
S.save(fig, HERE)

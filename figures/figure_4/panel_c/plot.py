"""Fig. 4c: cross-day retention (cross-day / within-day Kalman dSNR; median over participants of participant
medians) by days between training and test, continuous causal normalisation."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
R = pd.read_csv(os.path.join(HERE, "retention.csv"))
bins = ["1-3", "4-10", "11-30", "31-90", "91-180", "181-365"]

fig = S.figure_mm(84, 56)
S.title(fig, "Median retention higher for SBP at every gap")
c = S.ax_mm(fig, 14, 8, 66, 33)
S.outward(c)
x = np.arange(len(bins))
for st, col, lab in [("SBP_log", S.SBP, "SBP"), ("tx4.5+SUB", S.TWO, "Two counts")]:
    yv = R[R.set == st].set_index("gap_days").retention.loc[bins].values
    c.plot(x, yv, color=col, lw=1.5, marker="o", ms=4.2, mec="white", mew=0.7)
    c.text(5.18, yv[-1], lab, color=col, fontsize=S.FS, fontweight="bold", va="center")
c.set_xticks(x); c.set_xticklabels([b.replace("-", "–") for b in bins], fontsize=S.FS, rotation=30, ha="right",
                                    rotation_mode="anchor")
c.set_xlim(-0.3, 6.2); c.set_ylim(0.2, 0.92); c.set_yticks([0.2, 0.4, 0.6, 0.8])
c.set_xlabel("Days between training and test"); c.set_ylabel("Cross-day / within-day dSNR")
S.save(fig, HERE)

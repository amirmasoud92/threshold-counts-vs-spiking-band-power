"""Fig. 5b: tolerable added white noise (5% loss of Kalman dSNR) per macaque session, SBP 250-5000 Hz against two
counts; filled where SBP tolerates more; hollow diamond at the medians."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
T = pd.read_csv(os.path.join(HERE, "tolerance.csv"))
tt, ts = T.two_counts_uv.values.astype(float), T.sbp_uv.values.astype(float)

fig = S.figure_mm(48, 59)
S.title(fig, "SBP tolerates more noise\nin most sessions")
b = S.ax_mm(fig, 12, 10, 33, 33)
b.plot([0, 15], [0, 15], color=S.RULE, lw=0.6, ls=(0, (2, 2)))
above = ts > tt
b.plot(tt[above], ts[above], "o", ms=3.8, color=S.SBP, mec="white", mew=0.5)
b.plot(tt[~above], ts[~above], "o", ms=3.8, mfc="white", mec=S.SBP, mew=0.8)
b.plot(np.median(tt), np.median(ts), "D", ms=6, mfc="none", mec=S.INK, mew=1.0, zorder=4)
b.set_xlim(0, 15); b.set_ylim(0, 15); b.set_xticks([0, 5, 10, 15]); b.set_yticks([0, 5, 10, 15])
b.set_aspect("equal")
b.set_xlabel("Two-count tolerance (µV)"); b.set_ylabel("SBP tolerance (µV)")
S.outward(b)
S.save(fig, HERE)

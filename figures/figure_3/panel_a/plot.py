"""Fig. 3a: two counts / SBP (dSNR) for the Kalman filter, ridge regression, MLP and GRU; participant medians over
held-out array-sessions (grey; T6 and T11 labelled) and their median."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
M = pd.read_csv(os.path.join(HERE, "participant_medians.csv"), index_col=0)
decs = ["kalman", "ridge", "mlp", "gru"]

fig = S.figure_mm(80, 64)
S.title(fig, "Ratio falls from Kalman to GRU")
a = S.ax_mm(fig, 13, 9, 62, 43)
S.band(a, 0.95, 1.05); S.refline(a, 1.0)
x = np.arange(4)
for p in M.index:
    hl = p in ("T6", "T11")
    col = S.INK2 if hl else S.GREY
    a.plot(x, M.loc[p, decs].values, color=col, lw=0.9 if hl else 0.8, zorder=1)
    a.plot(x, M.loc[p, decs].values, "o", ms=3.2, color=col, mew=0, zorder=2)
    if hl:
        a.text(3.12, M.loc[p, "gru"], p, fontsize=S.FS, color=S.INK2, va="center")
medv = M[decs].median().values
a.plot(x, medv, color=S.TWO, lw=1.6, zorder=3)
a.plot(x, medv, "o", ms=5.5, color=S.TWO, mec="white", mew=0.8, zorder=4)
a.text(3.12, medv[-1] + 0.006, "median", fontsize=S.FS, color=S.TWO, va="center")
a.set_xticks(x); a.set_xticklabels(["Kalman", "Ridge", "MLP", "GRU"])
a.set_xlim(-0.3, 3.55); a.set_ylim(0.75, 1.07)
a.set_ylabel("Two counts / SBP (dSNR)")
S.outward(a)
S.save(fig, HERE)

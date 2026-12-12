"""Fig. 3b: GRU two counts / SBP (participant medians) for each of five training seeds."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
V = pd.read_csv(os.path.join(HERE, "seeds.csv"), index_col=0)

fig = S.figure_mm(54, 64)
S.title(fig, "Every GRU seed below 1")
b = S.ax_mm(fig, 12, 9, 38, 43)
S.band(b, 0.95, 1.05); S.refline(b, 1.0)
for i, p in enumerate(V.index):
    v = V.loc[p].values
    b.plot([i, i], [v.min(), v.max()], color=S.TWO, lw=1.0, alpha=0.6, solid_capstyle="butt")
    b.plot(np.full(len(v), i), v, "o", ms=2.8, color=S.TWO, mew=0, alpha=0.9)
b.set_xticks(range(len(V))); b.set_xticklabels(V.index, fontsize=S.FS)
b.set_xlim(-0.6, 6.6); b.set_ylim(0.75, 1.07)
b.set_xlabel("GRU, five seeds")
b.tick_params(axis="x", length=0)
S.outward(b, which=("left",))
S.save(fig, HERE)

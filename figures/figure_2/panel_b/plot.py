"""Fig. 2b: two counts / SBP (Kalman dSNR) per participant with 90% moving-block interval and +-5% verdict, the two
arrays of each two-array participant (ticks), the replication participant T2 and the random-effects estimate with
its 90% interval (thick) and 90% prediction interval (dashed)."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
P = pd.read_csv(os.path.join(HERE, "participants.csv")).set_index("participant")
A = pd.read_csv(os.path.join(HERE, "arrays.csv"))
RE = pd.read_csv(os.path.join(HERE, "random_effects.csv")).iloc[0]
order = ["T5", "T6", "T7", "T8", "T9", "T10", "T11"]

fig = S.figure_mm(80, 73)
S.title(fig, "Equivalent in 5 of 7 participants")
b = S.ax_mm(fig, 24, 11.5, 52, 47.5)
ypos = {p: len(order) - i + 1.4 for i, p in enumerate(order)}
ypos["T2"] = 1.2
yp = 0.0
S.band(b, 0.95, 1.05, axis="x"); S.refline(b, 1.0, axis="x")
b.axhline(0.6, color=S.LIGHT, lw=0.5, xmin=0.02, xmax=0.98)
for p in order + ["T2"]:
    r = P.loc[p]; yy = ypos[p]
    b.plot([r.lo, r.hi], [yy, yy], color=S.TWO, lw=1.4, solid_capstyle="butt", zorder=2)
    diff = r.verdict == "different"
    b.plot(r.ratio, yy, "X" if diff else "o", ms=5.6 if diff else 5.2,
           mfc="white" if r.verdict == "inconclusive" else S.TWO, mec=S.TWO, mew=0.9, zorder=3)
    for k, (_, ra) in enumerate(A[A.participant == p].sort_values("array").iterrows()):
        b.plot(ra.ratio, yy + (0.32 if k == 0 else -0.32), "|", ms=4.2, mew=1.0, color=S.INK2, zorder=3)
b.plot([RE.prediction_lo, RE.prediction_hi], [yp, yp], color=S.INK, lw=0.7, ls=(0, (2, 1.5)), solid_capstyle="butt")
b.plot([RE.lo, RE.hi], [yp, yp], color=S.INK, lw=2.2, solid_capstyle="butt")
b.plot(RE.estimate, yp, "D", ms=5.5, color=S.INK, mec="white", mew=0.8, zorder=4)
b.set_yticks([ypos[p] for p in order] + [ypos["T2"], yp])
b.set_yticklabels(order + ["T2", "Random effects"])
b.get_yticklabels()[-1].set_fontweight("bold"); b.get_yticklabels()[-1].set_color(S.INK)
b.tick_params(axis="y", length=0, pad=3)
b.spines["left"].set_visible(False)
b.set_xlim(0.76, 1.15); b.set_ylim(-0.8, len(order) + 2.2)
b.set_xticks([0.8, 0.9, 1.0, 1.1])
b.set_xlabel("Two counts / SBP (Kalman dSNR)")
S.outward(b, which=("bottom",))
kk = S.ax_mm(fig, 22, 5.4, 58, 4.6); kk.set_xlim(0, 58); kk.set_ylim(0, 4.6); kk.axis("off")
for xk, mk, fc, lab in [(1, "o", S.TWO, "equivalent"), (17, "o", "white", "inconclusive"), (35, "X", S.TWO, "different")]:
    kk.plot(xk, 2.3, mk, ms=4.6, mfc=fc, mec=S.TWO, mew=0.9)
    kk.text(xk + 1.8, 2.3, lab, fontsize=S.FS, color=S.INK2, va="center")
S.save(fig, HERE)

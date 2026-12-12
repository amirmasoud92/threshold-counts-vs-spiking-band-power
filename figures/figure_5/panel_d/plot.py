"""Fig. 5d: Kalman dSNR ratio of two counts to SBP 250-5000 Hz and to SBP 300-1000 Hz (median over sessions, 90%
moving-block session bootstrap band) against added white noise; grey: +-5% equivalence band. Line styles as in Fig. 5c
(solid: SBP 250-5000 Hz; dashed: SBP 300-1000 Hz)."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
P = pd.read_csv(os.path.join(HERE, "dsnr_ratio.csv"))
w = P[P.feature == "SBP_250_5000"].sort_values("noise_uv")
n = P[P.feature == "SBP_300_1000"].sort_values("noise_uv")

fig = S.figure_mm(44, 59)
S.title(fig, "Ratio to SBP falls\nwith added noise")
d = S.ax_mm(fig, 14, 10, 27, 35)
S.band(d, 0.95, 1.05); S.refline(d, 1.0)
d.fill_between(w.noise_uv, w.lo, w.hi, color=S.SBP, alpha=0.20, lw=0, zorder=1)
d.fill_between(n.noise_uv, n.lo, n.hi, color=S.SBP_300, alpha=0.12, lw=0, zorder=1)
d.plot(w.noise_uv, w.ratio, color=S.SBP, lw=1.4, marker="o", ms=3.4, mec="white", mew=0.6, zorder=3)
d.plot(n.noise_uv, n.ratio, color=S.SBP_300, lw=1.2, ls=S.DASH, marker="o", ms=3.2, mfc="white", mec=S.SBP_300, mew=0.8, zorder=4)
d.set_xlim(0, 24); d.set_ylim(0.55, 1.2); d.set_xticks([0, 8, 16, 24]); d.set_yticks([0.6, 0.8, 1.0, 1.2])
d.set_xlabel("Added white noise\n(µV RMS)"); d.set_ylabel("Two counts / power\nfeature (dSNR)", linespacing=1.0)
d.text(24, 1.198, "counts better", fontsize=S.FS, color=S.INK2, ha="right", va="top", style="italic")
d.text(24, 0.553, "SBP better", fontsize=S.FS, color=S.INK2, ha="right", va="bottom", style="italic")
S.outward(d)
S.save(fig, HERE)

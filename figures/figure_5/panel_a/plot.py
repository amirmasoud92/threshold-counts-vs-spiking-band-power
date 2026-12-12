"""Fig. 5a: Kalman dSNR relative to the noiseless recording (median over macaque sessions) against added white noise
(uV RMS after the 250-5000 Hz filter), for three power features and two count features."""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import style as S  # noqa: E402

S.setup()
R = pd.read_csv(os.path.join(HERE, "relative_dsnr.csv"))
SETS = [("SBP_log", "SBP (250–5000 Hz)", S.SBP, "-"), ("SBP300_log", "Narrow-band SBP (300–1000 Hz)", S.SBP_300, S.DASH),
        ("SBP250_3000_log", "250–3000 Hz power", S.SBP_250_5000, S.DOT), ("tx4.5+SUB", "Two counts", S.TWO, "-"),
        ("tx4.5", "−4.5σ count", S.TX45_EDGE, S.DASH)]

fig = S.figure_mm(96, 59)
S.title(fig, "Counts lose dSNR at\nlower added noise")
a = S.ax_mm(fig, 12, 10, 34, 35)
S.refline(a, 0.95, ls=(0, (2, 2)), color=S.RULE)
for s, lab, col, ls in SETS:
    g = R[R.set == s].sort_values("noise_uv")
    a.plot(g.noise_uv, g.relative_dsnr, color=col, ls=ls, lw=1.4, label=lab)
a.set_xlim(0, 24); a.set_ylim(0.28, 1.03); a.set_xticks([0, 8, 16, 24])
a.set_xlabel("Added white noise\n(µV RMS)"); a.set_ylabel("dSNR / noiseless")
a.legend(loc="center left", bbox_to_anchor=(1.04, 0.5), fontsize=S.FS, handlelength=2.2, labelspacing=0.5)
S.outward(a)
S.save(fig, HERE)

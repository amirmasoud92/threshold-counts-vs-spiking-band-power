"""Reaches of monkey Indy (self-paced reaches to successive targets).

Each change of target position starts a reach; label = unit vector from cursor to the new target at target
onset. Movement latency of a reach: first sample after onset at which cursor speed exceeds 20% of that
reach's peak speed; the session latency is the median over reaches (rounded to 10 ms). Decoding window:
300 ms from onset + latency. A reach is kept if the next target appears after the window and the
cursor-target distance at onset is at least 10 mm.
"""
import numpy as np

WIN = 30


def reaches(z):
    """`z`: dict with bin start times `tb` and behaviour `t_beh`, `cursor`, `target`.
    Returns window-start bins, labels, onset distances and the session latency (bins)."""
    tb0 = float(z["tb"][0]); nb = len(z["tb"])
    t = z["t_beh"]; cur = z["cursor"]; tgt = z["target"]
    on = np.flatnonzero(np.any(np.diff(tgt, axis=0) != 0, 1)) + 1
    dt = np.median(np.diff(t))
    spd = np.r_[0, np.linalg.norm(np.diff(cur, axis=0), axis=1)] / dt
    lat = []
    for i, o in enumerate(on[:-1]):
        s = spd[o:on[i + 1]]
        if len(s) > 5 and s.max() > 0:
            lat.append(np.argmax(s > 0.2 * s.max()) * dt)
    rt = int(round(np.median(lat) / 0.01))
    keep_on, U, dist = [], [], []
    for i, o in enumerate(on[:-1]):
        b0 = int(round((t[o] - tb0) / 0.01))
        if t[on[i + 1]] < t[o] + (rt + WIN) * 0.01 or b0 + rt + WIN >= nb or b0 < 0:
            continue
        e = tgt[o] - cur[o]; dd = np.linalg.norm(e)
        if dd < 10:
            continue
        keep_on.append(b0); U.append(e / dd); dist.append(dd)
    return np.array(keep_on), np.array(U), np.array(dist), rt

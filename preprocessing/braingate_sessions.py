"""BrainGate decoding sessions: session sets, trials, intended-direction label and decoding window.

Session files are the `decoding/<participant>/*.mat` files of the data release (Hahn et al., Dryad,
doi:10.5061/dryad.x0k6djj1h); the post-implant day is the third field of the file name.
"""
import glob
import os

import numpy as np
import pandas as pd

PARTICIPANTS = ["T5", "T6", "T7", "T8", "T9", "T10", "T11"]
WIN = 30            # decoding window, 10-ms bins (300 ms)
MIN_TRIALS = 150
T5_COORDINATE_CHANGE_DAY = 2107


def _day(f):
    return int(os.path.basename(f).split("_")[2])


def all_sessions(decoding_dir, participants=PARTICIPANTS):
    """Every decoding session of T5-T11, without T5 sessions within 30 days of the coordinate change."""
    sel = []
    for pid in participants:
        for f in sorted(glob.glob(os.path.join(decoding_dir, pid, "*.mat")), key=_day):
            if pid == "T5" and abs(_day(f) - T5_COORDINATE_CHANGE_DAY) <= 30:
                continue
            sel.append(f)
    return sel


def _evenly_spaced(files, k):
    idx = np.unique(np.linspace(0, len(files) - 1, min(k, len(files))).round().astype(int))
    return [files[i] for i in idx]


def development_sessions(decoding_dir):
    """Up to 20 sessions per participant, evenly spaced over implant time; used to choose analysis settings."""
    allf = all_sessions(decoding_dir)
    sel = []
    for pid in PARTICIPANTS:
        sel += _evenly_spaced([f for f in allf if os.path.basename(f).startswith(pid + "_")], 20)
    return sel


def heldout_sessions(decoding_dir):
    """Every session not in the development set."""
    dev = {os.path.basename(f) for f in development_sessions(decoding_dir)}
    return [f for f in all_sessions(decoding_dir) if os.path.basename(f) not in dev]


def electrode_scaling_sessions(decoding_dir):
    """Up to 15 held-out sessions per participant, evenly spaced over implant days.

    Used for the electrode-scaling curves and for the network comparison (their arrays form the
    160 held-out array-sessions)."""
    byp = {}
    for f in heldout_sessions(decoding_dir):
        byp.setdefault(os.path.basename(f).split("_")[0], []).append(f)
    return [f for p in byp for f in _evenly_spaced(sorted(byp[p], key=_day), 15)]


def folds_for(block_id, n):
    """Ten folds of contiguous task blocks (contiguous trials if a session has fewer than four blocks)."""
    ub = pd.unique(block_id)
    if len(ub) >= 4:
        return [np.flatnonzero(np.isin(block_id, g)) for g in np.array_split(ub, min(10, len(ub)))]
    return np.array_split(np.arange(n), 10)


def session_trials(d, release_utils, rt_steps, win=WIN, min_trials=MIN_TRIALS):
    """Trials, onset label and decoding window of one session (`d`: loadmat(..., simplify_cells=True)).

    A trial is one "go" period with the cursor far from the target (session-specific rule of the release).
    Label: unit vector from cursor to target 40 ms after trial onset. Window: `win` bins starting at the
    participant's median reaction time `rt_steps[pid]`. Returns None if fewer than `min_trials` trials remain.
    """
    U_ = release_utils
    pid = str(d["participant_id"]); day = int(d["post_implant_day"]); sid = f"{pid}_day_{day}"
    cur = np.asarray(d["cursor_position"], float)[:, :2]; tgt = np.asarray(d["target_position"], float)[:, :2]
    err = tgt - cur
    ep = np.column_stack([d["trials"]["trial_start_index"], d["trials"]["trial_end_index"]]).astype(int)
    blk = np.asarray(d["trials"]["block_id"])
    far = U_.resolve_decoding_far_distance(pid, session_id=sid)
    keep = U_.far_distance_epoch_mask(err, ep, bin_size=0.01, far_distance=far)
    ref = max(1, U_.duration_to_samples(U_.FAR_DISTANCE_REFERENCE_TIME, 0.01))
    rt = rt_steps[pid]; T = cur.shape[0]
    ok = keep & (ep[:, 0] + rt + win < T)
    ep, blk = ep[ok], blk[ok]
    e0 = err[ep[:, 0] + ref]; Lo = e0 / np.linalg.norm(e0, axis=1, keepdims=True)
    good = np.all(np.isfinite(Lo), 1)
    ep, blk, Lo = ep[good], blk[good], Lo[good]
    n = len(ep)
    if n < min_trials:
        return None
    L = rt + win
    return dict(session_id=sid, participant_id=pid, day=day, n_trials=n, label=Lo, block=blk,
                folds=folds_for(blk, n), bin_index=ep[:, 0:1] + np.arange(L)[None], window=slice(rt, rt + win), rt=rt)

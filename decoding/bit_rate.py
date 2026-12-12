"""Decoding performance against transmitted bit rate (development sessions).

Streams at bin widths of 10, 20 and 50 ms (sums of the 10-ms counts; means of the 10-ms SBP):
  counts: tx4.5, tx3, and the pair (tx4.5, SUB) coded jointly;
  SBP: quantised to 1-3 bits, uniform over the 1st-99th percentile of the first 60 s in SBP ('lin') or in log SBP
       ('log'), decoded from the bin centres; unquantised SBP listed at a nominal 32 bits per bin.
Rate: static Huffman code per electrode built on the first 60 s (each symbol of the session receives a
pseudo-count of 1), mean code length on the rest of the session, bits per second per electrode, averaged over the
array; also the cross-entropy under the same probabilities (arithmetic-coding rate).
Each stream is held over its bin on the 10-ms grid and decoded with ridge regression and the Kalman filter.
"""
import heapq
from collections import Counter

import numpy as np
import scipy.io as sio

from decoding.kalman import kalman_cv
from decoding.ridge import ridge_cv
from feature_extraction.braingate_features import array_features
from preprocessing.braingate_sessions import session_trials
from preprocessing.normalisation import active_counts, active_power, causal_z, robust_causal
from statistical_analysis.performance import ang_err, dsnr

WIDTHS = [1, 2, 5]  # 10-ms bins


def huff_lengths(counts):
    """Huffman code lengths for a dict symbol -> count."""
    if len(counts) == 1:
        return {k: 1 for k in counts}
    h = [(c, i, (k,)) for i, (k, c) in enumerate(counts.items())]; heapq.heapify(h)
    ln = {k: 0 for k in counts}; i = len(h)
    while len(h) > 1:
        c1, _, s1 = heapq.heappop(h); c2, _, s2 = heapq.heappop(h)
        for k in s1 + s2:
            ln[k] += 1
        heapq.heappush(h, (c1 + c2, i, s1 + s2)); i += 1
    return ln


def code_cost(sym, w):
    """Bits per second per electrode, averaged over electrodes: (static Huffman, cross-entropy)."""
    cal_n = 6000 // w; hb, xe = [], []
    for j in range(sym.shape[1]):
        s = sym[:, j]; cal = Counter(s[:cal_n].tolist())
        for k in np.unique(s):
            cal[int(k)] = cal.get(int(k), 0) + 1
        ln = huff_lengths(cal); tot = sum(cal.values())
        u, cnt = np.unique(s[cal_n:], return_counts=True); nr = max(cnt.sum(), 1)
        hb.append(sum(ln[int(k)] * c for k, c in zip(u, cnt)) / nr)
        xe.append(sum(-np.log2(cal[int(k)] / tot) * c for k, c in zip(u, cnt)) / nr)
    return float(np.mean(hb)) * 100 / w, float(np.mean(xe)) * 100 / w


def rebin(F, k, how):
    T = (F.shape[0] // k) * k
    G = F[:T].reshape(T // k, k, -1)
    return G.sum(1) if how == "sum" else G.mean(1)


def hold(G, k, T):
    H = np.repeat(G, k, axis=0)
    if H.shape[0] < T:
        H = np.vstack([H, np.repeat(H[-1:], T - H.shape[0], 0)])
    return H[:T]


def rate_session(path, release_utils, rt_steps):
    d = sio.loadmat(path, simplify_cells=True)
    S = session_trials(d, release_utils, rt_steps)
    if S is None:
        return []
    Lo, folds, bidx, ws = S["label"], S["folds"], S["bin_index"], S["window"]
    T = np.asarray(d["cursor_position"]).shape[0]
    base = {k: S[k] for k in ["session_id", "participant_id", "day", "n_trials"]}
    el = d["electrodes"]
    rows = []
    for a in sorted(set(np.asarray(el["array"]).astype(str))):
        raw = array_features(d, release_utils.array_channel_indices(el, a))
        actc = {k: active_counts(raw[k], bidx, ws) for k in ["tx_3", "tx_4_5", "SUB"]}
        s = raw["sbp"]; acts = active_power(s, bidx, ws)
        pos = s[s > 0]; floor = np.percentile(pos, 0.1) if pos.size else 1e-12

        def decode(Z, m, stream, w, bits, quant, rate, xent=np.nan):
            Xb = Z[bidx][:, :, m]; Xw = Xb[:, ws].mean(1)
            for dec, D in [("ridge", ridge_cv(Xw, Lo, folds)), ("kalman", kalman_cv(Xb, Lo, folds, ws))]:
                md, f45 = ang_err(Lo, D)
                rows.append(dict(base, array=a, stream=stream, bin_ms=10 * w, bits=bits, quantiser=quant,
                                 bits_per_s=rate, bits_per_s_xent=xent, decoder=dec, n_feat=int(m.sum()),
                                 dsnr=dsnr(Lo, D), ang_med_deg=md, frac_45=f45))

        for w in WIDTHS:
            cw = {k: rebin(raw[k], w, "sum").astype(int) for k in ["tx_3", "tx_4_5", "SUB"]}
            for stream, ks, sym in [("tx4.5", ["tx_4_5"], cw["tx_4_5"]), ("tx3", ["tx_3"], cw["tx_3"]),
                                    ("tx4.5+SUB", ["tx_4_5", "SUB"], cw["tx_4_5"] * 256 + np.clip(cw["SUB"], 0, 255))]:
                Z = np.concatenate([causal_z(hold(cw[k].astype(float), w, T)) for k in ks], 1)
                m = np.concatenate([actc[k] for k in ks])
                rate, xent = code_cost(sym, w)
                decode(Z, m, stream, w, np.nan, "none", rate, xent)
            sw = rebin(s, w, "mean")
            decode(robust_causal(hold(sw, w, T)), acts, "SBP", w, np.nan, "float", 32.0 * 100 / w)
            decode(causal_z(np.log(np.maximum(hold(sw, w, T), floor))), acts, "SBP", w, np.nan, "float_log", 32.0 * 100 / w)
            cal = sw[: 6000 // w]
            for quant in ["lin", "log"]:
                x = sw if quant == "lin" else np.log(np.maximum(sw, floor))
                c0 = cal if quant == "lin" else np.log(np.maximum(cal, floor))
                lo = np.percentile(c0, 1, axis=0); hi = np.percentile(c0, 99, axis=0); span = np.where(hi > lo, hi - lo, 1.0)
                for b in [1, 2, 3]:
                    q = np.clip(np.floor((x - lo) / span * 2 ** b), 0, 2 ** b - 1).astype(int)
                    centre = lo + (q + 0.5) / 2 ** b * span
                    rate, xent = code_cost(q, w)
                    Zq = robust_causal(hold(centre, w, T)) if quant == "lin" else causal_z(hold(centre, w, T))
                    decode(Zq, acts, "SBP", w, b, quant, rate, xent)
    return rows

"""Front ends on raw broadband Utah-array recordings, with added amplifier noise.

Monkey Indy (O'Doherty et al., Zenodo, doi:10.5281/zenodo.583331; 96 channels, 24,414.0625 Hz) and monkeys N and L
(Brochier et al. 2018; 30 kHz). Independent Gaussian noise is added to every raw channel before filtering,
scaled so that its RMS after the 250-5000 Hz filter equals L uV. Per noise condition and 10-ms bin:
  250-5000 Hz (causal 4th-order Butterworth band-pass; common average reference after filtering):
      negative crossings of -3 and -4.5 robust SD (1.4826 x median |x| over the first 60 s of the noisy signal)
      and the mean square (SBP);
  300-1000 Hz and 250-3000 Hz (causal 4th-order Butterworth band-pass of the common-average-referenced signal):
      mean absolute value (narrow-band SBP and 250-3000 Hz power).
For monkey Indy the 250-5000 Hz signal is taken at every 2nd sample (12.2 kS/s); the other bands at full rate.
"""
import zlib

import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi, sosfilt, sosfilt_zi
from scipy.sparse import csr_matrix

FS_INDY = 24414.0625
BIN = 0.01
CONDS = [("white", 0), ("white", 2), ("white", 4), ("white", 6), ("white", 8), ("white", 12), ("white", 16), ("white", 24),
         ("pink", 4), ("pink", 8)]
PINK_B = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])  # 1/f noise (IIR approximation)
PINK_A = np.array([1, -2.494956002, 2.017265875, -0.522189400])
BANDS = {"sbp300": (300, 1000), "sbp250_3000": (250, 3000)}


def tag(c):
    return f"{c[0]}{c[1]}"


# ------------------------------------------------------------------ binning of chunked sample streams
def bins_of(b, nb):
    """Sparse bin-assignment matrix for one chunk of samples with bin indices b."""
    ok = b < nb
    if not ok.any():
        return None
    b0 = int(b[ok][0]); nl = int(b[ok][-1]) - b0 + 1
    S = csr_matrix((np.ones(int(ok.sum())), (b[ok] - b0, np.flatnonzero(ok))), shape=(nl, len(b)))
    return S, b0, nl, b


def binsum(arr, B, out):
    """Add per-bin sums of `arr` to `out`."""
    if B is None:
        return
    S, b0, nl, _ = B
    out[b0:b0 + nl] += S @ arr


def bincross(cr, B, out):
    """Add per-bin event counts of a boolean event array to `out`."""
    if B is None:
        return
    _, b0, nl, b = B
    r, c = np.nonzero(cr)
    bb = b[r] - b0; ok = bb < nl
    n = out.shape[1]
    out[b0:b0 + nl] += np.bincount(bb[ok] * n + c[ok], minlength=nl * n).reshape(nl, n).astype(out.dtype)


# ------------------------------------------------------------------ added noise
def gain(kind, rng, fs, sos_c):
    """RMS of unit white (or pink) noise after the 250-5000 Hz filter; scales the added noise to L uV in band."""
    w = rng.standard_normal(int(fs * 20))
    if kind == "pink":
        w = lfilter(PINK_B, PINK_A, w)
    return float(sosfilt(sos_c, w)[int(fs):].std())


def make_noise(G):
    def noisy(x, c, st, nrng):
        kind, L = c
        if L == 0:
            return x
        w = nrng.standard_normal(x.shape).astype(np.float64)
        if kind == "pink":
            w, st[("pinkz", c)] = lfilter(PINK_B, PINK_A, w, axis=0, zi=st[("pinkz", c)])
        return x + (L / G[kind]) * w
    return noisy


# ------------------------------------------------------------------ monkey Indy
def indy_noise_features(nwb_path, session_id, conds=CONDS):
    """10-ms features of every noise condition for one Indy session (NWB broadband file).

    One noise realisation per condition, shared by all features of that condition. Returns a dict with
    `<cond>_tx3`, `<cond>_tx45`, `<cond>_ms`, `<cond>_sbp300`, `<cond>_sbp250_3000` (bins x channels), the bin
    start times `tb`, the robust SDs and the noise gains."""
    import h5py
    FS, SPB = FS_INDY, FS_INDY * BIN
    CHUNK, CAL = int(FS * 10), int(FS * 60)
    SOS_C = butter(4, [250, 5000], "bandpass", fs=FS, output="sos")
    SOS_B = {k: butter(4, f, "bandpass", fs=FS, output="sos") for k, f in BANDS.items()}
    rng = np.random.default_rng(zlib.crc32(session_id.encode()))
    G = {k: gain(k, rng, FS, SOS_C) for k in ["white", "pink"]}
    noisy = make_noise(G)
    f = h5py.File(nwb_path, "r")
    bb = f["acquisition/timeseries/broadband"]
    data = bb["data"]; conv = float(data.attrs["conversion"]) * 1e6
    K, nch = data.shape
    t0 = float(bb["timestamps"][0]); t_end = t0 + (K - 1) / FS
    nb = int(np.floor((t_end - t0) / BIN))

    def fresh_state():
        st = {c: sosfilt_zi(SOS_C)[:, :, None] * np.zeros((1, 1, nch)) for c in conds}
        st.update({("pinkz", c): lfilter_zi(PINK_B, PINK_A)[:, None] * np.zeros((1, nch)) for c in conds if c[0] == "pink"})
        st.update({(k, c): sosfilt_zi(s)[:, :, None] * np.zeros((1, 1, nch)) for k, s in SOS_B.items() for c in conds})
        return st

    def noise_streams():
        return {c: np.random.default_rng(zlib.crc32((session_id + str(c)).encode())) for c in conds}

    # robust SD of the first 60 s of each noisy, filtered, referenced signal
    st = fresh_state(); nrng = noise_streams()
    absv = {c: [] for c in conds}
    for s0 in range(0, min(K, CAL), CHUNK):
        x = data[s0:min(min(K, CAL), s0 + CHUNK)].astype(np.float64) * conv
        for c in conds:
            y, st[c] = sosfilt(SOS_C, noisy(x, c, st, nrng[c]), axis=0, zi=st[c])
            first = (-s0) % 2; yd = y[first::2]; yd = yd - yd.mean(1, keepdims=True)
            absv[c].append(np.abs(yd[::4]).astype(np.float32))
    sd = {c: 1.4826 * np.median(np.vstack(a), 0) for c, a in absv.items()}

    # features (the noise streams restart from their seeds, so the calibration saw the same noise)
    st = fresh_state(); nrng = noise_streams()
    F = {}
    for c in conds:
        for q in ["tx3", "tx45"]:
            F[f"{tag(c)}_{q}"] = np.zeros((nb, nch), np.uint8)
        for q in ["ms"] + list(BANDS):
            F[f"{tag(c)}_{q}"] = np.zeros((nb, nch))
    cnt_full = np.zeros((nb, 1)); cnt_dec = np.zeros((nb, 1)); prev = {}
    for s0 in range(0, K, CHUNK):
        x = data[s0:min(K, s0 + CHUNK)].astype(np.float64) * conv
        idx_full = np.arange(s0, s0 + len(x)); Bf = bins_of(np.floor(idx_full / SPB).astype(np.int64), nb)
        first = (-s0) % 2; g = np.arange(s0 + first, s0 + len(x), 2); Bd = bins_of(np.floor(g / SPB).astype(np.int64), nb)
        binsum(np.ones((len(x), 1)), Bf, cnt_full); binsum(np.ones((len(g), 1)), Bd, cnt_dec)
        for c in conds:
            xn = noisy(x, c, st, nrng[c])
            y, st[c] = sosfilt(SOS_C, xn, axis=0, zi=st[c])
            yd = y[first::2]; yd = yd - yd.mean(1, keepdims=True)
            p = prev.get(c, yd[:1]); yy = np.vstack([p, yd]); prev[c] = yd[-1:]
            for q, k in [("tx3", 3.0), ("tx45", 4.5)]:
                th = -k * sd[c]
                bincross((yy[1:] < th) & (yy[:-1] >= th), Bd, F[f"{tag(c)}_{q}"])
            binsum(yd ** 2, Bd, F[f"{tag(c)}_ms"])
            xc = xn - xn.mean(1, keepdims=True)
            for k, s in SOS_B.items():
                yb, st[(k, c)] = sosfilt(s, xc, axis=0, zi=st[(k, c)])
                binsum(np.abs(yb), Bf, F[f"{tag(c)}_{k}"])
    for k in F:
        if not (k.endswith("tx3") or k.endswith("tx45")):
            den = cnt_dec if k.endswith("_ms") else cnt_full
            F[k] = (F[k] / np.maximum(den, 1)).astype(np.float32)
    return dict(tb=t0 + np.arange(nb) * BIN, fs=FS, gain_white=G["white"], gain_pink=G["pink"],
                **{f"sd_{tag(c)}": v for c, v in sd.items()}, **F)


def indy_behaviour(mat_path):
    """Time stamps, cursor and target positions (250 Hz) from the session's companion .mat file."""
    import h5py
    m = h5py.File(mat_path, "r")
    return dict(t_beh=m["t"][()].ravel(), cursor=m["cursor_pos"][()].T, target=m["target_pos"][()].T)


# ------------------------------------------------------------------ monkeys N and L
def good_channels(X, conv, fs):
    """Channels whose 250-5000 Hz robust SD (first 60 s) lies within [0.2, 5] x the median, with <= 0.1% saturated samples."""
    CAL = int(fs * 60)
    y0 = sosfilt(butter(4, [250, 5000], "bandpass", fs=fs, output="sos"), np.asarray(X[:CAL], np.float32) * conv, axis=0)
    sd_none = 1.4826 * np.median(np.abs(y0), 0); sat = (np.abs(np.asarray(X[:CAL])) >= 32760).mean(0)
    med = np.median(sd_none)
    return (sd_none > 0.2 * med) & (sd_none < 5 * med) & (sat < 0.001)


def brochier_noise_features(X, conv, fs, session_id, conds=CONDS):
    """As `indy_noise_features`, at full rate and on the good channels (common average of good channels).
    `X`: samples x channels int16 array; `conv`: uV per unit."""
    K = X.shape[0]
    good = good_channels(X, conv, fs)
    g = np.flatnonzero(good); ng = len(g)
    CAL = int(fs * 60); BINS = int(round(fs * 0.01)); CHUNK = BINS * 1000
    SOS_C = butter(4, [250, 5000], "bandpass", fs=fs, output="sos")
    SOS_B = {k: butter(4, f, "bandpass", fs=fs, output="sos") for k, f in BANDS.items()}
    rng = np.random.default_rng(zlib.crc32(session_id.encode()))
    G = {k: gain(k, rng, fs, SOS_C) for k in ["white", "pink"]}
    noisy = make_noise(G)

    def fresh_state():
        st = {c: sosfilt_zi(SOS_C)[:, :, None] * np.zeros((1, 1, ng)) for c in conds}
        st.update({("pinkz", c): lfilter_zi(PINK_B, PINK_A)[:, None] * np.zeros((1, ng)) for c in conds if c[0] == "pink"})
        st.update({(k, c): sosfilt_zi(s)[:, :, None] * np.zeros((1, 1, ng)) for k, s in SOS_B.items() for c in conds})
        return st

    sd = {}
    for c in conds:
        st = fresh_state(); nr = np.random.default_rng(zlib.crc32((session_id + str(c)).encode())); cal = []
        for s0 in range(0, CAL, CHUNK):
            x = np.asarray(X[s0:min(CAL, s0 + CHUNK)][:, g], np.float32).astype(np.float64) * conv
            y, st[c] = sosfilt(SOS_C, noisy(x, c, st, nr), axis=0, zi=st[c])
            cal.append(np.abs(y - y.mean(1, keepdims=True)))
        sd[c] = 1.4826 * np.median(np.vstack(cal), 0)
    nb = K // BINS
    st = fresh_state(); nrng = {c: np.random.default_rng(zlib.crc32((session_id + str(c)).encode())) for c in conds}
    F = {}
    for c in conds:
        for q in ["tx3", "tx45"]:
            F[f"{tag(c)}_{q}"] = np.zeros((nb, ng), np.uint8)
        for q in ["ms"] + list(BANDS):
            F[f"{tag(c)}_{q}"] = np.zeros((nb, ng), np.float32)
    prev = {}
    for s0 in range(0, nb * BINS, CHUNK):
        s1 = min(nb * BINS, s0 + CHUNK); b0 = s0 // BINS; nbc = (s1 - s0) // BINS
        x = np.asarray(X[s0:s1][:, g], np.float32).astype(np.float64) * conv
        for c in conds:
            xn = noisy(x, c, st, nrng[c])
            y, st[c] = sosfilt(SOS_C, xn, axis=0, zi=st[c])
            yc = y - y.mean(1, keepdims=True)
            F[f"{tag(c)}_ms"][b0:b0 + nbc] = (yc ** 2).reshape(nbc, BINS, ng).mean(1)
            p = prev.get(c, yc[:1]); yy = np.vstack([p, yc]); prev[c] = yc[-1:]
            for q, k in [("tx3", 3.0), ("tx45", 4.5)]:
                cr = (yy[1:] < -k * sd[c]) & (yy[:-1] >= -k * sd[c])
                F[f"{tag(c)}_{q}"][b0:b0 + nbc] = cr.reshape(nbc, BINS, ng).sum(1)
            xc = xn - xn.mean(1, keepdims=True)
            for k, s in SOS_B.items():
                yb, st[(k, c)] = sosfilt(s, xc, axis=0, zi=st[(k, c)])
                F[f"{tag(c)}_{k}"][b0:b0 + nbc] = np.abs(yb).reshape(nbc, BINS, ng).mean(1)
    return dict(bin=BINS, good=good, fs=fs, gain_white=G["white"], gain_pink=G["pink"],
                **{f"sd_{tag(c)}": v for c, v in sd.items()}, **F)

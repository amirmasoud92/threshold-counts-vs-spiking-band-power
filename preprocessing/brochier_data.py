"""Reach-to-grasp recordings of monkeys N and L (Brochier et al. 2018, Sci. Data 5:180055).

Raw data (.ns5/.ns6, 30 kHz, int16), electrode positions from the session .odml, and correct trials from the
digital events of the session .nev (codes as in the dataset's reachgraspio.py): trial start (65296), the two
LED cues before switch release, which give grip type (side grip SG, precision grip PG) and load force (low LF,
high HF), switch release (SR, movement onset) and reward. Correct trial: both cues, SR, and reward within 3 s
after SR.
"""
import os
import re
import struct

import numpy as np
import pandas as pd

SG, PG, LF, HF = {65354, 65370}, {65349, 65365}, {65353, 65369}, {65350, 65366}
SR = set(range(65381, 65392)) - {65384, 65388, 65391}
RW = {65440, 65504, 65509, 65510, 65513, 65514}


def electrodes(odml):
    """Electrode table: acquisition ID, connector bank and pin, grid column and row, impedance."""
    txt = open(odml, encoding="utf-8", errors="ignore").read()
    pat = re.compile(r"<value>([^<]*)<.*?</value>\s*<name>(\w+)</name>|<name>(Electrode_\d+)</name>", re.S)
    props, el = {}, []
    for m in pat.finditer(txt):
        if m.group(3):
            el.append(dict(ID=int(props["ID"]), bank=int(props["BankID"]), pin=int(props["PinID"]),
                           caid=int(props["ConnectorAlignedID"]), impedance=float(props["Impedance"])))
            props = {}
        else:
            props[m.group(2)] = m.group(1).strip()
    E = pd.DataFrame(el)
    E["col"] = (E.caid - 1) % 10; E["row"] = (E.caid - 1) // 10
    return E


def open_raw(data_dir, session):
    """Memory-mapped raw samples x channels, uV per unit, sampling rate, electrode positions (mm) and start timestamp."""
    fn = [f for f in os.listdir(data_dir) if f.startswith(session) and f[-4:] in (".ns5", ".ns6")][0]
    path = os.path.join(data_dir, fn)
    with open(path, "rb") as f:
        h = f.read(314)
        if h[:8] == b"NEURALCD":
            hb = struct.unpack("<I", h[10:14])[0]; nch = struct.unpack("<I", h[310:314])[0]
            ext = f.read(66 * nch)
            ids = np.array([struct.unpack("<H", ext[i * 66 + 2:i * 66 + 4])[0] for i in range(nch)])
            f.seek(hb); p = f.read(9); ts0, n = struct.unpack("<II", p[1:9]); off = hb + 9
        else:
            nch = struct.unpack("<I", h[28:32])[0]; f.seek(32); ids = np.frombuffer(f.read(4 * nch), "<u4").astype(int)
            off = 32 + 4 * nch; n = (os.path.getsize(path) - off) // (2 * nch); ts0 = 0
    X = np.memmap(path, "<i2", "r", offset=off, shape=(int(n), nch))
    E = electrodes(os.path.join(data_dir, session + ".odml")).set_index("ID").loc[ids].reset_index()
    xy = E[["col", "row"]].values.astype(float) * 0.4
    return dict(X=X, conv=0.25, fs=30000, xy=xy, ts0=int(ts0), n=int(n))


def events(data_dir, session):
    """Time stamps and codes of the digital events."""
    fn = os.path.join(data_dir, session + ".nev")
    h = open(fn, "rb").read(336)
    hb, pb = struct.unpack("<I", h[12:16])[0], struct.unpack("<I", h[16:20])[0]
    raw = np.fromfile(fn, np.uint8, offset=hb); n = len(raw) // pb; raw = raw[:n * pb].reshape(n, pb)
    ts = raw[:, 0:4].copy().view("<u4").ravel(); pid = raw[:, 4:6].copy().view("<u2").ravel()
    d = pid == 0
    return ts[d].astype(np.int64), raw[d, 8:10].copy().view("<u2").ravel().astype(int)


def trials(ts, code):
    """Correct trials: switch-release time stamp, grip type and load force."""
    starts = np.flatnonzero(code == 65296)
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(code)
        cs, tt = code[s:e], ts[s:e]
        srk = [i for i, c in enumerate(cs) if c in SR]
        if not srk:
            continue
        i_sr = srk[0]
        cues = cs[:i_sr]
        grip = "SG" if any(c in SG for c in cues) else ("PG" if any(c in PG for c in cues) else None)
        force = "LF" if any(c in LF for c in cues) else ("HF" if any(c in HF for c in cues) else None)
        rw = [i for i, c in enumerate(cs) if c in RW and tt[i] - tt[i_sr] <= 3 * 30000 and i > i_sr]
        if grip and force and rw:
            out.append(dict(t_sr=int(tt[i_sr]), grip=grip, force=force))
    return pd.DataFrame(out)

"""Neural-network decoders trained within sessions.

MLP : window-averaged features standardised on the training folds; 1-2 hidden layers (GELU, dropout).
GRU : causal single-layer gated recurrent unit over the 10-ms bins from trial onset (input dropout); its output
      is averaged over the decoding window, as for the Kalman filter.
Training: AdamW, full batch, mean-squared error to the label, early stopping on a contiguous 15% of the
training trials (patience 30 epochs, at most 400). Predictions are calibrated linearly on the training trials.
Tuning: 12 random configurations per network and feature set from SPACE, scored by the median dSNR over
3 development sessions per participant (first array) on 3 of the 10 block folds; the best configuration per
network and feature set is in TUNED. Evaluation: ensemble (mean output) of seeds 0-2.
`fixed_mlp_cv` is the one-hidden-layer network used in the robustness analyses.
"""
import math
import warnings

import numpy as np
import torch

from decoding.kalman import calibrate

SPACE = {"mlp": dict(layers=[1, 2], width=[64, 128, 256], dropout=[0.0, 0.2, 0.5], wd=[1e-4, 1e-3, 1e-2, 1e-1], lr=[1e-3, 3e-3, 1e-2]),
         "gru": dict(layers=[1], width=[32, 64, 128], dropout=[0.0, 0.2, 0.5], wd=[1e-4, 1e-3, 1e-2, 1e-1], lr=[1e-3, 3e-3, 1e-2])}
TUNED = {"gru|SBP_log": dict(layers=1, width=128, dropout=0.5, wd=0.1, lr=0.003),
         "gru|tx4.5+SUB": dict(layers=1, width=128, dropout=0.5, wd=0.1, lr=0.003),
         "mlp|SBP_log": dict(layers=2, width=128, dropout=0.5, wd=0.01, lr=0.003),
         "mlp|tx4.5+SUB": dict(layers=2, width=128, dropout=0.5, wd=0.01, lr=0.01)}
TUNING_FOLDS = [0, 4, 8]


def random_configs(kind, rng, n=12):
    """Random configurations drawn from SPACE."""
    return [{k: v[rng.integers(len(v))] for k, v in SPACE[kind].items()} for _ in range(n)]


class MLP(torch.nn.Module):
    def __init__(self, p, cfg):
        super().__init__()
        mods, d = [], p
        for _ in range(cfg["layers"]):
            mods += [torch.nn.Linear(d, cfg["width"]), torch.nn.GELU(), torch.nn.Dropout(cfg["dropout"])]; d = cfg["width"]
        mods.append(torch.nn.Linear(d, 2)); self.f = torch.nn.Sequential(*mods)

    def forward(self, x):  # x: n x p (window averages)
        return self.f(x)


class GRU(torch.nn.Module):
    def __init__(self, p, cfg, ws):
        super().__init__()
        self.inp = torch.nn.Dropout(cfg["dropout"])
        self.g = torch.nn.GRU(p, cfg["width"], batch_first=True)
        self.out = torch.nn.Linear(cfg["width"], 2); self.ws = ws

    def forward(self, x):  # x: n x L x p
        h, _ = self.g(self.inp(x))
        return self.out(h[:, self.ws]).mean(1)


def train_predict(kind, X, U, tr, te, cfg, ws, seed, device="cuda:0"):
    """Train on trials `tr` and return the outputs for every trial. X: trials x bins x features (float32)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if kind == "mlp":
        Xw = X[:, ws].mean(1)
        mu, sd = Xw[tr].mean(0), Xw[tr].std(0); sd[sd == 0] = 1
        Xin = (Xw - mu) / sd
    else:
        mu = X[tr].reshape(-1, X.shape[2]).mean(0); sd = X[tr].reshape(-1, X.shape[2]).std(0); sd[sd == 0] = 1
        Xin = (X - mu) / sd
    # validation: a contiguous 15% of the training trials (in trial order, i.e. blocks)
    trs = np.sort(tr); nv = max(10, int(0.15 * len(trs))); st = rng.integers(0, len(trs) - nv)
    va = trs[st:st + nv]; fit = np.setdiff1d(trs, va)
    Xt = torch.tensor(Xin, device=device); Ut = torch.tensor(U, device=device)
    net = (MLP(X.shape[2], cfg) if kind == "mlp" else GRU(X.shape[2], cfg, ws)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, best_state, bad = np.inf, None, 0
    fi, vi = torch.tensor(fit, device=device), torch.tensor(va, device=device)
    for _ in range(400):
        net.train(); opt.zero_grad()
        loss = ((net(Xt[fi]) - Ut[fi]) ** 2).mean(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(((net(Xt[vi]) - Ut[vi]) ** 2).mean())
        if vl < best - 1e-5:
            best, bad = vl, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 30:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        P = net(Xt).cpu().numpy()
    return P


def cv_net(kind, X, U, fold_pairs, cfg, ws, seeds, device="cuda:0"):
    """Cross-validated, calibrated outputs per seed (seeds x trials x 2). fold_pairs: (test, train) index pairs."""
    n = len(U); D = np.full((len(seeds), n, 2), np.nan)
    for te, tr in fold_pairs:
        for si, s in enumerate(seeds):
            P = train_predict(kind, X, U, tr, te, cfg, ws, s, device)
            D[si, te] = calibrate(P[tr], U[tr], P[te])
    return D


def full_folds(folds, n):
    return [(te, np.setdiff1d(np.arange(n), te)) for te in folds]


def sub_folds(folds, n, frac, seed=0):
    """Training-size control: test folds unchanged; each training set reduced to a contiguous (circular) run
    of ceil(frac x n_train) training trials starting at a random position."""
    out = []
    for fi, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), te)
        k = math.ceil(frac * len(tr))
        st = np.random.default_rng(1000 * seed + fi).integers(0, len(tr))
        out.append((te, np.sort(tr[(st + np.arange(k)) % len(tr)])))
    return out


def fixed_mlp_cv(X, U, folds, seed=0):
    """One hidden layer (32 tanh units, L2 alpha = 1) on window-averaged features standardised on training folds."""
    from sklearn.neural_network import MLPRegressor
    n = len(U); D = np.full((n, 2), np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        Xtr, Xte = X[tr], X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd == 0] = 1
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = MLPRegressor(hidden_layer_sizes=(32,), activation="tanh", alpha=1.0, max_iter=400,
                             random_state=seed).fit(Xtr, U[tr])
        D[te] = calibrate(m.predict(Xtr), U[tr], m.predict(Xte))
    return D

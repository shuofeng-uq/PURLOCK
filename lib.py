"""Shared, device-aware PURLOCK implementation.

The construction of Section IV (Haar keys from a seeded PRG, secret dimension reweighting, exact purification), plus:
  * GPU support and chunked obfuscation;
  * the ablation variants of Table "ablation" (w/o DR, w/o OP, w/o dual-level, w/o LR);
  * macro-F1, timing and result bookkeeping helpers.

Row-vector convention throughout: f~_e = f_e Q_e S, f~_i = f_i Q_i.
"""
import json, math, os, time
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VEHICLE = {0, 1, 8, 9}  # CIFAR-10 airplane, automobile, ship, truck


# ---------------------------------------------------------------- bookkeeping
@contextmanager
def timed(store, key):
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    yield
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    store[key] = store.get(key, 0.0) + time.perf_counter() - t


class Results:
    """Append-only JSON log: {run_name: {seed: metrics}}. Re-running a seed overwrites it."""

    def __init__(self, path, config=None):
        self.path = path
        self.R = json.load(open(path)) if os.path.exists(path) else {"config": config or {}, "runs": {}}
        if config:
            self.R["config"] = config

    def log(self, name, seed, res):
        self.R["runs"].setdefault(name, {})[str(seed)] = res
        short = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
        print(f"[seed {seed}] {name:44s} {short}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        json.dump(self.R, open(self.path, "w"), indent=1)

    def done(self, name, seed):
        return str(seed) in self.R["runs"].get(name, {})


def load_cache(path, device="cpu"):
    """Feature cache written by features.py; features are stored in fp16 and returned as fp32."""
    c = torch.load(path, map_location="cpu", weights_only=False)
    for k in list(c):
        if torch.is_tensor(c[k]) and c[k].dtype == torch.float16:
            c[k] = c[k].float()
        if torch.is_tensor(c[k]) and k.startswith(("fe_", "fi_", "y_", "y2_", "pub_fe", "pub_fi")):
            c[k] = c[k].to(device)
    return c


# ---------------------------------------------------------------- key material
def haar_orthogonal(dim, gen, device=DEV, dtype=torch.float32):
    """Haar-distributed orthogonal matrix (QR of a Gaussian with sign fix, Mezzadri 2007).

    The Gaussian is drawn on the CPU from the seeded generator so that the key does not
    depend on the GPU; the QR runs on `device`.
    """
    a = torch.randn(dim, dim, generator=gen, dtype=torch.float64).to(device)
    q, r = torch.linalg.qr(a)
    return (q * torch.sign(torch.diagonal(r)).unsqueeze(0)).to(dtype)


class Key:
    """Secret key material held by the data owner.

    variant: "full"  -> Haar Q_e, Q_i and secret scale sigma*rho (PURLOCK)
             "no_dr" -> no dimension reweighting (S = I)
             "no_op" -> no orthogonal perturbation (Q = I), reweighting only
    """

    def __init__(self, d_e, d_i, groups, seed, variant="full", device=DEV, dtype=torch.float32):
        gen = torch.Generator().manual_seed(seed)
        self.variant, self.groups, self.d_e = variant, groups, d_e
        if variant == "no_op":
            self.Q_e, self.Q_i = torch.eye(d_e, device=device, dtype=dtype), torch.eye(d_i, device=device, dtype=dtype)
        else:
            self.Q_e, self.Q_i = haar_orthogonal(d_e, gen, device, dtype), haar_orthogonal(d_i, gen, device, dtype)
        # secret positive factor per group, log-uniform in [1/4, 4]
        self.rho = torch.exp((torch.rand(groups, generator=gen, dtype=torch.float64) * 2 - 1) * math.log(4)).to(device, dtype)
        self.sigma = None
        if variant == "no_dr":
            self.rho = torch.ones(groups, device=device, dtype=dtype)
            self.sigma = torch.ones(groups, device=device, dtype=dtype)

    def scale_vector(self):
        per_group = self.sigma * self.rho
        return per_group.repeat_interleave(self.d_e // self.groups)

    @torch.no_grad()
    def obfuscate(self, fe, fi, bs=8192):
        """Obfuscate (fe, fi); the first call fits sigma (do it on the owner's training split)."""
        dev = self.Q_e.device
        oe, oi = [], []
        for k in range(0, fe.size(0), bs):
            oe.append((fe[k:k + bs].to(dev) @ self.Q_e))
            oi.append((fi[k:k + bs].to(dev) @ self.Q_i))
        oe, oi = torch.cat(oe), torch.cat(oi)
        if self.sigma is None:
            self.sigma = oe.view(oe.size(0), self.groups, -1).std(dim=(0, 2)) + 1e-8
        return (oe * self.scale_vector()).to(fe.device), oi.to(fi.device)


def groups_for(d_e, default=64):
    g = default
    while d_e % g:
        g //= 2
    return max(g, 1)


# ---------------------------------------------------------------- task module
class LowRankLinear(nn.Module):
    """x -> x V U + b, V: in x r, U: r x out. rank=None gives a full-rank (single matrix) layer."""

    def __init__(self, d_in, d_out, rank, bias=True):
        super().__init__()
        self.full = rank is None
        if self.full:
            self.V = nn.Parameter(torch.randn(d_in, d_out) / d_in ** 0.5)
            self.U = None
        else:
            self.V = nn.Parameter(torch.randn(d_in, rank) / d_in ** 0.5)
            self.U = nn.Parameter(torch.randn(rank, d_out) / rank ** 0.5)
        self.b = nn.Parameter(torch.zeros(d_out)) if bias else None

    def forward(self, x):
        y = x @ self.V if self.full else (x @ self.V) @ self.U
        return y + self.b if self.b is not None else y


class TaskModule(nn.Module):
    """N_t = L_i o L_e: h0 = L_e(f_e) + f_i, then a 2-layer MLP (paper Section IV).

    use_fe=False is the "w/o dual-level" ablation (only f_i is released);
    rank=None is the "w/o LR" ablation (full-rank purified layers).
    """

    def __init__(self, d_e, d_i, num_out, rank=32, hidden=256, use_fe=True, dropout=0.0):
        super().__init__()
        self.use_fe = use_fe
        self.L_e = LowRankLinear(d_e, d_i, rank, bias=False) if use_fe else None
        self.L_i1 = LowRankLinear(d_i, hidden, rank)
        self.drop = nn.Dropout(dropout)
        self.L_i2 = nn.Linear(hidden, num_out)

    def body(self, fe, fi):
        h0 = self.L_e(fe) + fi if self.use_fe else fi
        return self.drop(F.relu(self.L_i1(h0)))

    def forward(self, fe, fi):
        return self.L_i2(self.body(fe, fi))


@torch.no_grad()
def purify(model, key):
    """Copy of `model` expressed in the obfuscated basis (exact, Eqs. 14-16).

    V~_e = S^-1 Q_e^T V_e,  U~_e = U_e Q_i,  V~_i1 = Q_i^T V_i1
    For a full-rank L_e (U is None) the single matrix becomes S^-1 Q_e^T W_e Q_i.
    """
    import copy
    pm = copy.deepcopy(model)
    Qe, Qi = key.Q_e.to(model.L_i1.V.device), key.Q_i.to(model.L_i1.V.device)
    if model.use_fe:
        s_inv = (1.0 / key.scale_vector()).to(Qe.device).unsqueeze(1)
        if model.L_e.full:
            pm.L_e.V.copy_(s_inv * (Qe.T @ model.L_e.V @ Qi))
        else:
            pm.L_e.V.copy_(s_inv * (Qe.T @ model.L_e.V))
            pm.L_e.U.copy_(model.L_e.U @ Qi)
    pm.L_i1.V.copy_(Qi.T @ model.L_i1.V)
    return pm


class MLP(nn.Module):
    """Generic adaptive-adversary model on one or both released features."""

    def __init__(self, d_in, num_out, hidden=256, which="both"):
        super().__init__()
        self.which = which
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, num_out))

    def forward(self, fe, fi):
        x = {"fe": fe, "fi": fi}.get(self.which)
        if x is None:
            x = torch.cat([fe, fi], 1)
        return self.net(x)


class Linear2(nn.Module):
    def __init__(self, d_e, d_i, num_out):
        super().__init__()
        self.lin = nn.Linear(d_e + d_i, num_out)

    def forward(self, fe, fi):
        return self.lin(torch.cat([fe, fi], 1))


class NewHead(nn.Module):
    """Head replacement: reuse the purified body of a TaskModule, attach a new head."""

    def __init__(self, body, num_out):
        super().__init__()
        self.body_model = body
        self.head = nn.Linear(body.L_i2.in_features, num_out)

    def forward(self, fe, fi):
        return self.head(self.body_model.body(fe, fi))


# ---------------------------------------------------------------- training
def train(model, fe, fi, y, epochs=15, lr=1e-3, bs=256, opt="adam", seed=0, params=None,
          loss="ce", weight_decay=0.0):
    """Mini-batch training; data may live on CPU or GPU, the model is moved to DEV."""
    model.to(DEV)
    g = torch.Generator().manual_seed(seed)
    params = list(model.parameters()) if params is None else params
    if opt == "adam":
        o = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    else:
        o = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    lossf = F.cross_entropy if loss == "ce" else F.mse_loss
    n = y.size(0)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for k in range(0, n, bs):
            idx = perm[k:k + bs].to(fe.device)
            out = model(fe[idx].to(DEV), fi[idx].to(DEV))
            yy = y[idx].to(DEV)
            l = lossf(out.squeeze(-1), yy) if loss != "ce" else lossf(out, yy)
            o.zero_grad(set_to_none=True)
            l.backward()
            o.step()
    return model


@torch.no_grad()
def logits_of(model, fe, fi, bs=2048):
    model.to(DEV).eval()
    return torch.cat([model(fe[k:k + bs].to(DEV), fi[k:k + bs].to(DEV)) for k in range(0, fe.size(0), bs)])


@torch.no_grad()
def evaluate(model, fe, fi, y, bs=2048):
    """Accuracy, macro-F1, mean max-confidence and 15-bin ECE on the given (test) split."""
    probs = F.softmax(logits_of(model, fe, fi, bs), 1)
    y = y.to(DEV)
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    C = probs.size(1)
    f1s = []
    for c in range(C):
        tp = ((pred == c) & (y == c)).sum().float()
        fp = ((pred == c) & (y != c)).sum().float()
        fn = ((pred != c) & (y == c)).sum().float()
        if tp + fp + fn > 0:
            f1s.append((2 * tp / (2 * tp + fp + fn)).item())
    ece = torch.zeros((), device=DEV)
    bins = torch.linspace(0, 1, 16, device=DEV)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean() * (conf[m].mean() - correct[m].mean()).abs()
    return dict(acc=correct.mean().item(), f1=float(np.mean(f1s)), conf=conf.mean().item(), ece=ece.item())


def binary_labels(y, positive=VEHICLE):
    return torch.tensor([int(v in positive) for v in y.tolist()], device=y.device)


def subsample(n_total, k, seed, y=None):
    """k indices; class-balanced when labels are given and k >= #classes."""
    g = torch.Generator().manual_seed(seed)
    if y is None:
        return torch.randperm(n_total, generator=g)[:k]
    yc = y.cpu()
    classes = yc.unique()
    per = max(1, k // len(classes))
    idx = [torch.nonzero(yc == c).flatten()[torch.randperm(int((yc == c).sum()), generator=g)[:per]] for c in classes]
    return torch.cat(idx)[:k]


# ---------------------------------------------------------------- statistics
def mean_std(xs):
    xs = np.asarray(xs, dtype=float)
    return float(xs.mean()), float(xs.std(ddof=1)) if len(xs) > 1 else 0.0


def welch_p(a, b):
    from scipy.stats import ttest_ind
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(ttest_ind(a, b, equal_var=False).pvalue)


def common_args(ap):
    ap.add_argument("--cache", required=True, help="feature cache from features.py")
    ap.add_argument("--out", required=True, help="results JSON (appended)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--groups", type=int, default=64, help="number of reweighting groups (channels)")
    ap.add_argument("--data-on-cpu", action="store_true", help="keep features on CPU (low GPU memory)")
    return ap

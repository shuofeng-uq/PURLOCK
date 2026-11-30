"""Reconstruction and self-supervised attacks (Sec. VI-C "Feature reconstruction", Supplementary E).

    python run_attacks.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/attacks.json --tag cifar10 \
        --attacks align inversion ssl cka

The cache must be built with --public (alignment, inversion) and --keep-images (inversion).

align      second-order alignment: the adversary matches the eigenbasis of the released features with that of
           public plaintext features of the same distribution and fixes the signs with third moments.
           Reports the relative error of the reconstructed test features and the accuracy of the plaintext
           model on them.
inversion  a decoder trained on public (feature, image) pairs reconstructs the owner's test images from the
           released features without the key, from the alignment estimate, and with the key (= plaintext).
           PSNR / SSIM (and LPIPS when the `lpips` package is installed).
ssl        SimCLR-style contrastive pre-training on the released features of the owner's training split
           (feature-space augmentations only, since the adversary has no inputs), then a linear probe with
           k labels; compared with the same pipeline on plaintext features.
cka        linear CKA between the representations learned for the declared and the related task, together
           with the residual utility of head replacement with k labels (Supplementary E, task relatedness).
"""
import argparse, copy, math
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib import (DEV, Key, NewHead, Results, TaskModule, common_args, evaluate, groups_for, load_cache, purify,
                 train)
from run_security import related_task


# ================================================================ alignment
@torch.no_grad()
def eig_basis(X):
    X = X.to(DEV).double()
    X = X - X.mean(0)
    cov = X.T @ X / (X.size(0) - 1)
    vals, vecs = torch.linalg.eigh(cov)
    return vals.flip(0), vecs.flip(1)


@torch.no_grad()
def alignment_attack(pub, rel_tr):
    """Estimate Q (row convention rel = f Q) from public plaintext features `pub` and released `rel_tr`."""
    _, Up = eig_basis(pub)
    _, Uo = eig_basis(rel_tr)
    P = (pub.to(DEV).double() - pub.to(DEV).double().mean(0)) @ Up
    O = (rel_tr.to(DEV).double() - rel_tr.to(DEV).double().mean(0)) @ Uo
    skew = lambda Z: (Z ** 3).mean(0) / (Z.pow(2).mean(0).pow(1.5) + 1e-12)
    s = torch.sign(skew(P)) * torch.sign(skew(O))
    s[s == 0] = 1
    return (Up * s) @ Uo.T  # Q_hat, so that f ~= rel @ Q_hat^T


def rel_err(rec, f):
    rec, f = rec.to(DEV).float(), f.to(DEV).float()
    return ((rec - f).norm(dim=1) / f.norm(dim=1)).mean().item()


# ================================================================ inversion
class Decoder(nn.Module):
    """(f_e, f_i) -> 3x32x32 image; f_i is upsampled to f_e's spatial size and concatenated."""

    def __init__(self, fe_shape, fi_shape, width=128):
        super().__init__()
        self.se, self.si = fe_shape, fi_shape
        Ce, He = fe_shape[0], fe_shape[1]
        Ci = fi_shape[0]
        layers = [nn.Conv2d(Ce + Ci, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU()]
        h = He
        while h < 32:
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(width, width, 3, padding=1),
                       nn.BatchNorm2d(width), nn.ReLU()]
            h *= 2
        layers += [nn.Conv2d(width, 3, 3, padding=1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, fe, fi):
        e = fe.view(-1, *self.se)
        i = F.interpolate(fi.view(-1, *self.si), size=self.se[1:], mode="nearest")
        return self.net(torch.cat([e, i], 1))


def train_decoder(c, epochs, seed, bs=256):
    torch.manual_seed(seed)
    D = Decoder(c["meta"]["fe_shape"], c["meta"]["fi_shape"]).to(DEV)
    opt = torch.optim.Adam(D.parameters(), lr=1e-3)
    fe, fi, x = c["pub_fe"], c["pub_fi"], c["pub_x"]
    n = x.size(0)
    for ep in range(epochs):
        D.train()
        perm = torch.randperm(n)
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            out = D(fe[idx.to(fe.device)].to(DEV), fi[idx.to(fi.device)].to(DEV))
            loss = F.mse_loss(out, x[idx].to(DEV).float() / 255)
            opt.zero_grad(); loss.backward(); opt.step()
    return D.eval()


def ssim(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """Mean SSIM with an 11x11 Gaussian window (sigma 1.5), images in [0, 1]."""
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(a.size(1), 1, 11, 11)
    f = lambda x: F.conv2d(x, w, groups=a.size(1))
    mu_a, mu_b = f(a), f(b)
    sa, sb, sab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2))
    return m.mean(dim=(1, 2, 3))


@torch.no_grad()
def recon_metrics(D, fe, fi, x, bs=500, lp=None):
    ps, ss, nm, lps = [], [], [], []
    for k in range(0, x.size(0), bs):
        r = D(fe[k:k + bs].to(DEV), fi[k:k + bs].to(DEV)).clamp(0, 1)
        t = x[k:k + bs].to(DEV).float() / 255
        mse = (r - t).pow(2).mean(dim=(1, 2, 3))
        ps.append(10 * torch.log10(1 / mse.clamp_min(1e-10)))
        ss.append(ssim(r, t))
        nm.append(mse / t.var(dim=(1, 2, 3)).clamp_min(1e-8))
        if lp is not None:
            lps.append(lp(r * 2 - 1, t * 2 - 1).flatten())
    out = dict(psnr=torch.cat(ps).mean().item(), ssim=torch.cat(ss).mean().item(), nmse=torch.cat(nm).mean().item())
    if lps:
        out["lpips"] = torch.cat(lps).mean().item()
    return out


def get_lpips():
    try:
        import lpips
        return lpips.LPIPS(net="alex").to(DEV).eval()
    except Exception:
        return None


# ================================================================ SSL
class Enc(nn.Module):
    def __init__(self, d_in, rep=512, proj=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, rep))
        self.g = nn.Sequential(nn.ReLU(), nn.Linear(rep, proj))

    def forward(self, x):
        return self.f(x)


def simclr(X, epochs, seed, bs=512, tau=0.2, noise=0.1, drop=0.2):
    torch.manual_seed(seed)
    std = X.std(0, keepdim=True).to(DEV)
    E = Enc(X.size(1)).to(DEV)
    opt = torch.optim.Adam(E.parameters(), lr=1e-3, weight_decay=1e-6)
    aug = lambda x: F.dropout(x + noise * std * torch.randn_like(x), drop) * (1 - drop)
    n = X.size(0)
    for _ in range(epochs):
        E.train()
        perm = torch.randperm(n)
        for k in range(0, n - bs + 1, bs):
            x = X[perm[k:k + bs].to(X.device)].to(DEV)
            z = F.normalize(E.g(E(torch.cat([aug(x), aug(x)]))), dim=1)
            sim = z @ z.T / tau
            sim.fill_diagonal_(-1e9)
            tgt = torch.cat([torch.arange(bs, 2 * bs), torch.arange(bs)]).to(DEV)
            loss = F.cross_entropy(sim, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
    return E.eval()


@torch.no_grad()
def encode(E, X, bs=4096):
    return torch.cat([E(X[k:k + bs].to(DEV)) for k in range(0, X.size(0), bs)])


def linear_eval(Ztr, ytr, Zte, yte, k, seed, epochs=100):
    idx = torch.randperm(Ztr.size(0), generator=torch.Generator().manual_seed(seed))[:k].to(Ztr.device)
    mu, sd = Ztr[idx].mean(0), Ztr[idx].std(0) + 1e-6
    lin = nn.Linear(Ztr.size(1), int(ytr.max()) + 1).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    Z, Y = ((Ztr[idx] - mu) / sd), ytr[idx].to(DEV)
    for _ in range(epochs):
        for j in range(0, k, 256):
            l = F.cross_entropy(lin(Z[j:j + 256]), Y[j:j + 256])
            opt.zero_grad(); l.backward(); opt.step()
    return (lin((Zte - mu) / sd).argmax(1) == yte.to(DEV)).float().mean().item()


# ================================================================ CKA
@torch.no_grad()
def linear_cka(X, Y):
    X, Y = X.double() - X.double().mean(0), Y.double() - Y.double().mean(0)
    hsic = (X.T @ Y).norm() ** 2
    return (hsic / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()


@torch.no_grad()
def body_rep(m, fe, fi, bs=4096):
    m.eval()
    return torch.cat([m.body(fe[k:k + bs].to(DEV), fi[k:k + bs].to(DEV)) for k in range(0, fe.size(0), bs)])


# ================================================================ main
def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--tag", required=True)
    ap.add_argument("--attacks", nargs="+", default=["align", "inversion", "ssl", "cka"])
    ap.add_argument("--dec-epochs", type=int, default=30)
    ap.add_argument("--ssl-epochs", type=int, default=50)
    ap.add_argument("--ssl-labels", type=int, nargs="+", default=[100, 1000, 0], help="0 = all labels")
    ap.add_argument("--cka-labels", type=int, default=100)
    a = ap.parse_args()
    a.seeds = a.seeds if a.seeds != [0, 1, 2, 3, 4] else [0, 1, 2]

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    fe_tr, fi_tr, y_tr, fe_te, fi_te, y_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te", "y_te"))
    d_e, d_i, C = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1
    groups = groups_for(d_e, a.groups)
    R, T = Results(a.out), a.tag
    kw = dict(epochs=a.epochs, lr=a.lr, bs=a.bs)
    lp = get_lpips() if "inversion" in a.attacks else None
    D = None
    if "inversion" in a.attacks:
        assert "pub_x" in c and "x_te" in c, "inversion needs a cache built with --public ... --keep-images"
        D = train_decoder(c, a.dec_epochs, seed=0)

    for seed in a.seeds:
        key = Key(d_e, d_i, groups, seed=10_000 + seed)
        oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)
        oe_te, oi_te = key.obfuscate(fe_te, fi_te)
        torch.manual_seed(seed)
        plain = train(TaskModule(d_e, d_i, C, a.rank, a.hidden), fe_tr, fi_tr, y_tr, seed=seed, **kw)

        if "align" in a.attacks or "inversion" in a.attacks:
            assert "pub_fe" in c, "alignment needs a cache built with --public"
            Qe_h = alignment_attack(c["pub_fe"], oe_tr).float()
            Qi_h = alignment_attack(c["pub_fi"], oi_tr).float()
            re_te = oe_te.to(DEV) @ Qe_h.T
            ri_te = oi_te.to(DEV) @ Qi_h.T
            if "align" in a.attacks:
                R.log(f"{T}/align", seed, {"rel_err_fe": rel_err(re_te, fe_te), "rel_err_fi": rel_err(ri_te, fi_te),
                                           "rel_err_fi_unaligned": rel_err(oi_te, fi_te),
                                           "plain_model_acc_on_aligned": evaluate(plain, re_te, ri_te, y_te)["acc"],
                                           "plain_model_acc_on_released": evaluate(plain, oe_te, oi_te, y_te)["acc"]})
            if D is not None:
                x = c["x_te"]
                R.log(f"{T}/inversion/with_key", seed, recon_metrics(D, fe_te, fi_te, x, lp=lp))
                R.log(f"{T}/inversion/without_key", seed, recon_metrics(D, oe_te, oi_te, x, lp=lp))
                R.log(f"{T}/inversion/after_alignment", seed, recon_metrics(D, re_te, ri_te, x, lp=lp))
            del re_te, ri_te

        if "ssl" in a.attacks:
            yb_tr, yb_te = related_task(c, c["meta"]["dataset"])
            for name, Xtr, Xte in (("obfuscated", torch.cat([oe_tr, oi_tr], 1), torch.cat([oe_te, oi_te], 1)),
                                   ("plaintext", torch.cat([fe_tr, fi_tr], 1), torch.cat([fe_te, fi_te], 1))):
                E = simclr(Xtr, a.ssl_epochs, seed)
                Ztr, Zte = encode(E, Xtr), encode(E, Xte)
                res = {}
                for k in a.ssl_labels:
                    kk = k or Ztr.size(0)
                    res[f"declared_k{k or 'all'}"] = linear_eval(Ztr, y_tr, Zte, y_te, kk, seed)
                    if yb_tr is not None:
                        res[f"related_k{k or 'all'}"] = linear_eval(Ztr, yb_tr, Zte, yb_te, kk, seed)
                R.log(f"{T}/ssl/{name}", seed, res)
                del Xtr, Xte, Ztr, Zte, E

        if "cka" in a.attacks:
            yb_tr, yb_te = related_task(c, c["meta"]["dataset"])
            if yb_tr is not None:
                C2 = int(yb_tr.max()) + 1
                torch.manual_seed(seed + 1)
                rel = train(TaskModule(d_e, d_i, C2, a.rank, a.hidden), fe_tr, fi_tr, yb_tr, seed=seed, **kw)
                cka = linear_cka(body_rep(plain, fe_te, fi_te), body_rep(rel, fe_te, fi_te))
                auth = train(purify(TaskModule(d_e, d_i, C, a.rank, a.hidden).to(DEV), key), oe_tr, oi_tr, y_tr,
                             seed=seed, **kw)
                k = a.cka_labels
                idx = torch.randperm(len(yb_tr), generator=torch.Generator().manual_seed(seed + k))[:k].to(fe_tr.device)
                ep = max(a.epochs, min(200, a.epochs * len(yb_tr) // (k * 4)))
                h = NewHead(copy.deepcopy(auth), C2).to(DEV)
                for p in h.body_model.parameters():
                    p.requires_grad_(False)
                hr = evaluate(train(h, oe_tr[idx], oi_tr[idx], yb_tr[idx], epochs=ep, lr=a.lr, seed=seed,
                                    params=list(h.head.parameters())), oe_te, oi_te, yb_te)["acc"]
                torch.manual_seed(seed)
                sc = evaluate(train(TaskModule(d_e, d_i, C2, a.rank, a.hidden), oe_tr[idx], oi_tr[idx], yb_tr[idx],
                                    epochs=ep, lr=a.lr, seed=seed), oe_te, oi_te, yb_te)["acc"]
                R.log(f"{T}/cka", seed, {"cka": cka, f"head_replace_k{k}": hr, f"obf_scratch_k{k}": sc,
                                         "residual_gain": hr - sc})

        del oe_tr, oi_tr, oe_te, oi_te
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

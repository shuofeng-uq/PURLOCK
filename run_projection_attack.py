"""Learned decoder on the exposed projections (Sec. VI-C "Feature reconstruction", Table VI, Supplementary E).

    python run_projection_attack.py --cache cache/c10_r18.pt --out results/projection_attack.json --tag cifar10

The cache must be built with --public ... --keep-images (the one used by run_attacks.py).

The processor trains the declared model on the obfuscated features, so it computes, exactly and without the key,
the first-layer projections of the *plaintext* features

    P = ( F_e V_e,  F_i U_e^T,  F_i V_1 )          (3r numbers per sample; the leakage L of Lemma 1)

where (V_e, U_e, V_1) is the initialization of the declared model, which the processor chose.  A decoder trained on
public (projection, image) pairs (CIFAR-100, same initialization) then reconstructs the owner's test images from
these projections.  This is the strongest transcript-only attack that Theorem 3 allows, and it replaces the
decoder-on-rotated-features baseline (NMSE > 1, i.e. worse than the mean image).

Runs (per seed, i.e. per initialization):
    {tag}/projection/full_r{r}      3r projections                       for r in --ranks
    {tag}/projection/no_dual_r{r}   only f_i released: F_i V_1 (r)        (Table VI(a), w/o dual-level)
    {tag}/projection/no_lr          full-rank layers: F_e W_e V_1 and F_i V_1 (hidden columns each)   (w/o LR)
    {tag}/projection/mean_image     predicts the mean public image (NMSE = 1 by definition, up to the test variance)
    {tag}/projection/with_key       the decoder of run_attacks.py on the plaintext features (upper bound)
Each run logs PSNR (dB), SSIM, NMSE and the number of exposed dimensions; for the first seed, the projections
computed from the actual transcript (obfuscated features + purified layers) are checked against the plaintext ones
(`transcript_max_abs_diff`) to document that the processor needs no key to obtain them.
Example reconstructions of the first 8 test images are written next to the results file (projection_examples_seed{s}.png).
"""
import argparse, math, os
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib import DEV, Key, Results, TaskModule, common_args, groups_for, load_cache, purify
from run_attacks import ssim, train_decoder, recon_metrics


# ---------------------------------------------------------------- projections
@torch.no_grad()
def projections(m, fe, fi, bs=8192):
    """Exposed first-layer projections of plaintext features for the declared model `m` (row convention)."""
    out = []
    for k in range(0, fi.size(0), bs):
        e, i = fe[k:k + bs].to(DEV), fi[k:k + bs].to(DEV)
        if m.use_fe:
            if m.L_e.full:                     # w/o LR: the processor sees F_e W_e only in the key basis,
                parts = [e @ (m.L_e.V @ m.L_i1.V)]   # but F_e W_e V_1 (hidden columns) in the clear
            else:                              # F_e V_e, F_i U_e^T
                parts = [e @ m.L_e.V, i @ m.L_e.U.T]
        else:
            parts = []
        parts.append(i @ m.L_i1.V)             # F_i V_1 (r columns, or `hidden` for w/o LR)
        out.append(torch.cat(parts, 1))
    return torch.cat(out)


@torch.no_grad()
def projections_from_transcript(pm, oe, oi):
    """The same quantities as the processor computes them: obfuscated features times the purified factors."""
    oe, oi = oe.to(DEV), oi.to(DEV)
    if pm.use_fe:
        parts = [oe @ pm.L_e.V @ pm.L_i1.V] if pm.L_e.full else [oe @ pm.L_e.V, oi @ pm.L_e.U.T]
    else:
        parts = []
    parts.append(oi @ pm.L_i1.V)
    return torch.cat(parts, 1)


# ---------------------------------------------------------------- decoder
class ProjDecoder(nn.Module):
    """z (d_p) -> 3x32x32 image: linear to 256x4x4, then three (upsample, conv, BN, ReLU) blocks."""

    def __init__(self, d_p, mu, sd, base=256):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.base = base
        self.fc = nn.Linear(d_p, base * 4 * 4)
        layers, w = [], base
        for w_next in (base // 2, base // 4, base // 4):
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(w, w_next, 3, padding=1),
                       nn.BatchNorm2d(w_next), nn.ReLU()]
            w = w_next
        layers += [nn.Conv2d(w, 3, 3, padding=1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        z = (z - self.mu) / self.sd
        h = F.relu(self.fc(z)).view(-1, self.base, 4, 4)
        return self.net(h)


def train_proj_decoder(P_pub, x_pub, epochs, seed, bs=256, lr=1e-3):
    torch.manual_seed(seed)
    mu, sd = P_pub.mean(0), P_pub.std(0).clamp_min(1e-6)
    D = ProjDecoder(P_pub.size(1), mu, sd).to(DEV)
    opt = torch.optim.Adam(D.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = x_pub.size(0)
    for ep in range(epochs):
        D.train()
        perm = torch.randperm(n)
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            out = D(P_pub[idx.to(P_pub.device)].to(DEV))
            loss = F.mse_loss(out, x_pub[idx].to(DEV).float() / 255)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return D.eval()


@torch.no_grad()
def metrics_from_images(rec_fn, n, x, bs=500):
    """PSNR / SSIM / NMSE of rec_fn(k0, k1) -> images in [0, 1] against the uint8 images x."""
    ps, ss, nm = [], [], []
    for k in range(0, n, bs):
        r = rec_fn(k, min(k + bs, n)).clamp(0, 1)
        t = x[k:k + bs].to(DEV).float() / 255
        mse = (r - t).pow(2).mean(dim=(1, 2, 3))
        ps.append(10 * torch.log10(1 / mse.clamp_min(1e-10)))
        ss.append(ssim(r, t))
        nm.append(mse / t.var(dim=(1, 2, 3)).clamp_min(1e-8))
    return dict(psnr=torch.cat(ps).mean().item(), ssim=torch.cat(ss).mean().item(), nmse=torch.cat(nm).mean().item())


def save_examples(path, rows, n=8):
    """rows: list of (label, images[n,3,32,32] in [0,1]); one row per entry."""
    try:
        from torchvision.utils import save_image
    except ImportError:
        return
    grid = torch.cat([r[:n].cpu() for _, r in rows], 0)
    save_image(grid, path, nrow=n, padding=1)
    open(os.path.splitext(path)[0] + ".txt", "w").write("\n".join(f"row {i + 1}: {lbl}" for i, (lbl, _) in enumerate(rows)) + "\n")


# ---------------------------------------------------------------- main
def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--variants", nargs="+", default=["full", "no_dual", "no_lr"])
    ap.add_argument("--dec-epochs", type=int, default=30)
    ap.add_argument("--no-with-key", action="store_true", help="skip the plaintext-feature decoder (upper bound)")
    a = ap.parse_args()
    a.seeds = a.seeds if a.seeds != [0, 1, 2, 3, 4] else [0, 1, 2]

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    assert "pub_x" in c and "x_te" in c, "needs a cache built with --public ... --keep-images"
    fe_tr, fi_tr, y_tr, fe_te, fi_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te"))
    pub_fe, pub_fi, pub_x, x_te = c["pub_fe"], c["pub_fi"], c["pub_x"], c["x_te"]
    d_e, d_i, C = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1
    groups = groups_for(d_e, a.groups)
    n_te = x_te.size(0)
    R, T = Results(a.out, config=vars(a)), a.tag
    out_dir = os.path.dirname(os.path.abspath(a.out))

    # reference points -------------------------------------------------------------------------------------
    mean_img = (pub_x.float() / 255).mean(0, keepdim=True).to(DEV)
    res_mean = metrics_from_images(lambda k0, k1: mean_img.expand(k1 - k0, -1, -1, -1), n_te, x_te)
    res_mean["d_exposed"] = 0
    R.log(f"{T}/projection/mean_image", 0, res_mean)
    D_key = None
    if not a.no_with_key:
        D_key = train_decoder(c, a.dec_epochs, seed=0)                     # plaintext features -> image
        res_key = recon_metrics(D_key, fe_te, fi_te, x_te)
        res_key["d_exposed"] = d_e + d_i
        R.log(f"{T}/projection/with_key", 0, res_key)

    for seed in a.seeds:
        examples = [("original", x_te[:8].float() / 255), ("mean image", mean_img.expand(8, -1, -1, -1))]
        key = Key(d_e, d_i, groups, seed=10_000 + seed)
        for v in a.variants:
            ranks = [None] if v == "no_lr" else a.ranks
            for r in ranks:
                name = f"{T}/projection/{v}" + ("" if r is None else f"_r{r}")
                torch.manual_seed(seed)                                   # the processor's initialization
                m = TaskModule(d_e, d_i, C, r, a.hidden, use_fe=(v != "no_dual")).to(DEV)
                P_pub = projections(m, pub_fe, pub_fi)
                P_te = projections(m, fe_te, fi_te)
                res = {"d_exposed": P_te.size(1)}
                if seed == a.seeds[0]:                                    # the projections need no key
                    oe, oi = key.obfuscate(fe_te[:1000], fi_te[:1000])
                    P_tr = projections_from_transcript(purify(m, key), oe, oi)
                    res["transcript_max_abs_diff"] = (P_tr - P_te[:1000]).abs().max().item()
                    res["projection_scale"] = P_te[:1000].abs().max().item()
                    del oe, oi, P_tr
                D = train_proj_decoder(P_pub, pub_x, a.dec_epochs, seed)
                res.update(metrics_from_images(lambda k0, k1: D(P_te[k0:k1].to(DEV)), n_te, x_te))
                R.log(name, seed, res)
                with torch.no_grad():
                    examples.append((f"{v}" + ("" if r is None else f" r={r}") + f" ({P_te.size(1)} dims)",
                                     D(P_te[:8].to(DEV)).clamp(0, 1)))
                del D, P_pub, P_te
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()
        if D_key is not None:
            with torch.no_grad():
                examples.append(("with key (plaintext features)", D_key(fe_te[:8].to(DEV), fi_te[:8].to(DEV)).clamp(0, 1)))
        save_examples(os.path.join(out_dir, f"projection_examples_{T.replace('/', '_')}_seed{seed}.png"), examples)


if __name__ == "__main__":
    main()

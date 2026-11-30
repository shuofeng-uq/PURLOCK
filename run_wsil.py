"""Unauthorized weakly-supervised image localization (WSIL) table: Grad-CAM on the released f_i map, scored with
deletion / insertion curves (Petsiuk et al., "RISE", BMVC 2018), plus the classifier's test acc / conf / ECE.

    python run_wsil.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/wsil.json --tag cifar10/resnet18
    python run_wsil.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/wsil.json --tag cifar10/resnet18 \
        --seeds 0 1 2 --n 1000 --steps 16 --save-figs figs/wsil --dp-eps 8

The cache must come from features.py --keep-images (needs x_te, extractor_state, meta fe_shape/fi_shape).

Rows (per seed; the key, init and data order change with the seed, as in run_security.py):
  * non_protection : lib.TaskModule trained on plaintext (f_e, f_i), applied to plaintext;
  * key_oblivious  : that plaintext-trained model applied to the obfuscated (f~_e, f~_i) of the same key;
  * adaptive       : a TaskModule trained from scratch, with all labels, on (f~_e, f~_i);
  * dpsgd_eps{e}   : optional (--dp-eps), TaskModule trained with run_dp.train_dp (Opacus DP-Adam) on plaintext,
                     applied to plaintext.  DP protects membership, not features, so it is the "DP does not stop
                     WSIL" reference row.  Skipped by default.
Classifier metrics (acc, f1, conf, ece) are lib.evaluate on the full cached test split; localization metrics use
the first --n test images, re-extracted in fp32 from x_te with N_f rebuilt from features.py + extractor_state.

Grad-CAM: the released f_i vector (obfuscated for rows key_oblivious/adaptive) is reshaped to meta["fi_shape"]
(C,H,W); with f_e held fixed (detached), take d logit[pred] / d f_i, channel weights = spatial mean of the gradient,
cam = ReLU(sum_c w_c A_c), bilinearly upsampled to the image size.  For an obfuscated row the (C,H,W) layout of
f~_i = f_i Q_i is exactly what the processor would have to assume; it carries no spatial meaning.  Ties (e.g. an
all-zero cam) are broken by the same random order as the random baseline; cam_zero_frac reports how often the
cam was identically zero.

Deletion / insertion: pixels are ranked by the heatmap (all channels of a pixel together), and in --steps steps
(k = 0..steps, k*P/steps pixels) the top-ranked pixels are deleted (set to the per-channel mean of x_te) or inserted
(into a Gaussian-blurred copy, kernel 11, sigma 5, as in RISE).  Each modified image is passed through N_f again,
re-obfuscated with the same key (sigma already fitted on the training split) for the obfuscated rows, and the
softmax probability of the class predicted on the unmodified image is recorded.  AUC = trapezoid over the
fraction axis [0, 1], averaged over images.  The same per-image random pixel order gives the random baselines;
    delta_del = AUC_del(random) - AUC_del(gradcam)     (> 0: the heatmap finds evidence faster than chance)
    delta_ins = AUC_ins(gradcam) - AUC_ins(random)     (> 0: same, for insertion)
"random" is an i.i.d. per-pixel order, as requested for the table.  Because a Grad-CAM upsampled from the H x W
f_i grid removes contiguous blobs while an i.i.d. order removes scattered pixels, the two paths perturb N_f
differently even for a meaningless heatmap; the *_randmap metrics therefore also use a spatially matched random
heatmap (i.i.d. uniform on the f_i grid, bilinearly upsampled like the cam), delta_*_map = the same differences
against it.  If delta (i.i.d.) and delta_map disagree for an obfuscated row, the i.i.d. delta is measuring this
shape effect, not localization; report delta_map (or both).
Every row of the table, including non-protection, is produced by this script, so the table is internally consistent.
Mean curves are logged under "<tag>/wsil_curves/<row>"; --save-figs writes Grad-CAM overlays (needs matplotlib).
"""
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F

from lib import DEV, Key, Results, TaskModule, common_args, evaluate, groups_for, load_cache, train
from features import ResNetStages, TinyCNN, to_input

LAYERS = ("layer1", "layer2", "layer3", "layer4")


# ---------------------------------------------------------------- extractor N_f
def build_extractor(c):
    """N_f exactly as the owner ran it (weights from extractor_state; no download needed)."""
    st = c["extractor_state"]
    ncls = st["head.weight"].shape[0]
    net = TinyCNN(ncls) if c["meta"]["model"] == "tinycnn" else ResNetStages(None, ncls)
    net.load_state_dict(st)
    return net.to(DEV).eval()


@torch.no_grad()
def extract(net, x, meta, bs=1024):
    """x: float pixels in [0, 255], (N,3,H,W) on DEV -> flattened (f_e, f_i) in fp32."""
    fe_n, fi_n = meta["fe"] or "layer1", meta["fi"] or "layer2"
    fes, fis = [], []
    for k in range(0, x.size(0), bs):
        h = to_input(x[k:k + bs], meta["weights"], meta["resize"])
        if isinstance(net, TinyCNN):
            st = net.stages(h)
        else:  # stop after the deeper of the two released stages
            st, h = {}, net.stem(h)
            for n in LAYERS:
                h = getattr(net, n)(h)
                st[n] = h
                if fe_n in st and fi_n in st:
                    break
        fes.append(st[fe_n].flatten(1)); fis.append(st[fi_n].flatten(1))
    return torch.cat(fes), torch.cat(fis)


# ---------------------------------------------------------------- Grad-CAM and curves
def gradcam(model, fe, fi, fi_shape, out_hw):
    """Grad-CAM on the f_i map; f_e is a constant.  Returns (raw cam upsampled, predicted class)."""
    model.eval()
    fi = fi.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(fe.detach(), fi)
        pred = logits.argmax(1)
        g, = torch.autograd.grad(logits.gather(1, pred[:, None]).sum(), fi)
    A, G = fi.detach().view(-1, *fi_shape), g.view(-1, *fi_shape)
    cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    return F.interpolate(cam, size=out_hw, mode="bilinear", align_corners=False)[:, 0], pred


def gaussian_blur(x, klen=11, sigma=5.0):
    t = torch.arange(klen, device=x.device, dtype=x.dtype) - (klen - 1) / 2
    k1 = torch.exp(-t ** 2 / (2 * sigma ** 2)); k1 = k1 / k1.sum()
    k = (k1[:, None] * k1[None, :]).expand(x.size(1), 1, klen, klen)
    return F.conv2d(F.pad(x, (klen // 2,) * 4, mode="reflect"), k, groups=x.size(1))


def ranks_from_scores(score):
    """score (B,P), higher = earlier; returns rank (B,P) of each pixel in the deletion/insertion order."""
    order = score.argsort(dim=1, descending=True, stable=True)
    r = torch.empty_like(order)
    r.scatter_(1, order, torch.arange(score.size(1), device=score.device).expand_as(order))
    return r


def curve_images(x, ranks, steps, mode, baseline, blurred):
    """(B,3,H,W) -> (B*(steps+1),3,H,W) images along the deletion ('del') or insertion ('ins') path."""
    B, _, H, W = x.shape
    P = H * W
    n_k = torch.round(torch.arange(steps + 1, device=x.device, dtype=torch.float32) * P / steps).long()
    mask = (ranks[:, None, :] < n_k[None, :, None]).view(B, steps + 1, 1, H, W)  # True = deleted / inserted
    if mode == "del":
        out = torch.where(mask, baseline.view(1, 1, 3, 1, 1), x[:, None])
    else:
        out = torch.where(mask, x[:, None], blurred[:, None])
    return out.reshape(B * (steps + 1), 3, H, W)


@torch.no_grad()
def class_prob(model, fe, fi, pred, steps, bs=4096):
    """Softmax prob of `pred` (B,) for features of B*(steps+1) images -> (B, steps+1)."""
    model.eval()
    lg = torch.cat([model(fe[k:k + bs], fi[k:k + bs]) for k in range(0, fe.size(0), bs)])
    p = F.softmax(lg, 1).view(pred.size(0), steps + 1, -1)
    return p.gather(2, pred.view(-1, 1, 1).expand(-1, steps + 1, 1))[..., 0]


def save_overlays(path, x, cams, probs, names, classes=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; --save-figs skipped", flush=True)
        return
    n, cols = x.size(0), 1 + len(names)
    fig, ax = plt.subplots(n, cols, figsize=(1.6 * cols, 1.6 * n), squeeze=False)
    img = x.permute(0, 2, 3, 1).cpu().numpy() / 255.0
    for i in range(n):
        ax[i, 0].imshow(img[i]); ax[i, 0].set_title("input" if i == 0 else "", fontsize=7)
        for j, nm in enumerate(names):
            cam = cams[nm][i].cpu().numpy()
            zero = cam.max() <= 0
            cam = cam / (cam.max() + 1e-12)
            ax[i, j + 1].imshow(img[i])
            # sequential single-hue map; opacity follows the cam so low-saliency pixels stay visible
            ax[i, j + 1].imshow(cam, cmap="Reds", alpha=0.65 * cam, vmin=0, vmax=1)
            ax[i, j + 1].set_title(f"{nm if i == 0 else ''}\np={probs[nm][i]:.2f}" + (" cam=0" if zero else ""),
                                   fontsize=6)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"saved {path}", flush=True)


# ---------------------------------------------------------------- main
def main():
    ap = common_args(argparse.ArgumentParser())
    ap.set_defaults(seeds=[0, 1, 2])
    ap.add_argument("--tag", required=True, help="name prefix in the results file, e.g. cifar10/resnet18")
    ap.add_argument("--n", type=int, default=1000, help="test images used for localization (first n of x_te)")
    ap.add_argument("--steps", type=int, default=16, help="deletion/insertion steps")
    ap.add_argument("--img-bs", type=int, default=100, help="images per localization batch (x (steps+1) forwards)")
    ap.add_argument("--save-figs", default=None, help="directory for Grad-CAM overlay PNGs (matplotlib)")
    ap.add_argument("--n-figs", type=int, default=8)
    ap.add_argument("--dp-eps", type=float, nargs="*", default=[], help="add DP-SGD rows (run_dp.train_dp, Opacus)")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    a = ap.parse_args()

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    for k in ("x_te", "extractor_state"):
        if k not in c:
            raise SystemExit(f"cache has no {k}: rebuild it with features.py --keep-images")
    meta = c["meta"]
    fi_shape = tuple(meta["fi_shape"])
    fe_tr, fi_tr, y_tr, fe_te, fi_te, y_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te", "y_te"))
    d_e, d_i, C = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1
    if len(fi_shape) != 3 or int(np.prod(fi_shape)) != d_i:
        raise SystemExit(f"f_i is not a (C,H,W) map: fi_shape={fi_shape}, d_i={d_i}")
    groups = groups_for(d_e, a.groups)
    R = Results(a.out)
    kw = dict(epochs=a.epochs, lr=a.lr, bs=a.bs)
    T, S = a.tag, a.steps

    net = build_extractor(c)
    x_all = c["x_te"][:a.n]
    n = x_all.size(0)
    baseline = c["x_te"].float().mean((0, 2, 3)).to(DEV)  # per-channel dataset mean (pixel units)
    # sanity: re-extraction reproduces the cached (fp16) test features
    fe_chk, fi_chk = extract(net, c["x_te"][:256].to(DEV).float(), meta)
    rel = lambda a_, b_: ((a_ - b_.to(DEV)).norm(dim=1) / b_.to(DEV).norm(dim=1).clamp_min(1e-12)).max().item()
    reext = dict(fe=rel(fe_chk, fe_te[:256]), fi=rel(fi_chk, fi_te[:256]))
    print(f"{T}: d_e={d_e} d_i={d_i} fi_shape={fi_shape} classes={C} n={n} steps={S} device={DEV} "
          f"re-extraction max rel. err vs cache: {reext}", flush=True)

    for seed in a.seeds:
        key = Key(d_e, d_i, groups, seed=10_000 + seed)
        oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)   # fits sigma on the owner's training split
        oe_te, oi_te = key.obfuscate(fe_te, fi_te)

        torch.manual_seed(seed)
        plain = train(TaskModule(d_e, d_i, C, a.rank, a.hidden), fe_tr, fi_tr, y_tr, seed=seed, **kw).eval()
        torch.manual_seed(seed + 100)
        adapt = train(TaskModule(d_e, d_i, C, a.rank, a.hidden), oe_tr, oi_tr, y_tr, seed=seed, **kw).eval()
        rows = [("non_protection", plain, False, evaluate(plain, fe_te, fi_te, y_te)),
                ("key_oblivious", plain, True, evaluate(plain, oe_te, oi_te, y_te)),
                ("adaptive", adapt, True, evaluate(adapt, oe_te, oi_te, y_te))]
        for eps in a.dp_eps:
            from run_dp import train_dp
            torch.manual_seed(seed)
            m, info = train_dp(TaskModule(d_e, d_i, C, a.rank, a.hidden), fe_tr, fi_tr, y_tr, eps, a.delta,
                               a.max_grad_norm, a.epochs, a.lr, a.bs, "adam", seed)
            rows.append((f"dpsgd_eps{eps:g}", m.eval(), False, {**evaluate(m, fe_te, fi_te, y_te), **info}))
        del oe_tr, oi_tr, oe_te, oi_te

        acc = {r[0]: {f"{m_}{b_}": [] for m_ in ("del", "ins") for b_ in ("", "_rand", "_randmap")} for r in rows}
        extra = {r[0]: dict(cam_zero=0, correct=0, p0=0.0) for r in rows}
        gen = torch.Generator().manual_seed(20_000 + seed)
        figs = None
        for b0 in range(0, n, a.img_bs):
            x = x_all[b0:b0 + a.img_bs].to(DEV).float()
            yb = y_te[b0:b0 + a.img_bs].to(DEV)
            B, H, W = x.size(0), x.size(2), x.size(3)
            blurred = gaussian_blur(x)
            u = torch.rand(B, H * W, generator=gen).to(DEV)  # per-image random order (and tie-break)
            um = torch.rand(B, 1, *fi_shape[1:], generator=gen).to(DEV)  # random heatmap on the f_i grid
            r_base = {"rand": ranks_from_scores(u),
                      "randmap": ranks_from_scores(F.interpolate(um, size=(H, W), mode="bilinear",
                                                                 align_corners=False).flatten(1) + 1e-6 * u)}
            fe0, fi0 = extract(net, x, meta)
            ob0 = key.obfuscate(fe0, fi0)
            view0 = lambda obf: ob0 if obf else (fe0, fi0)
            # plaintext features along the random-order paths are shared by all rows
            base_feats = {f"{m_}_{b_}": extract(net, curve_images(x, r, S, m_, baseline, blurred), meta)
                          for m_ in ("del", "ins") for b_, r in r_base.items()}
            cams, p_first = {}, {}
            for name, model, obf, _ in rows:
                fe_b, fi_b = view0(obf)
                cam, pred = gradcam(model, fe_b, fi_b, fi_shape, (H, W))
                mx = cam.flatten(1).amax(1)
                extra[name]["cam_zero"] += int((mx <= 0).sum())
                extra[name]["correct"] += int((pred == yb).sum())
                camn = cam.flatten(1) / mx.clamp_min(1e-12)[:, None]
                r_cam = ranks_from_scores(camn + 1e-6 * u)
                for m_ in ("del", "ins"):
                    for tagk, feats in ((m_, extract(net, curve_images(x, r_cam, S, m_, baseline, blurred), meta)),
                                        *((f"{m_}_{b_}", base_feats[f"{m_}_{b_}"]) for b_ in r_base)):
                        fe_m, fi_m = key.obfuscate(*feats) if obf else feats
                        p = class_prob(model, fe_m, fi_m, pred, S)
                        acc[name][tagk].append(p.cpu())
                        if tagk == "del":
                            extra[name]["p0"] += p[:, 0].sum().item()
                if a.save_figs and figs is None:
                    cams[name] = cam[:a.n_figs]
                    p_first[name] = acc[name]["del"][-1][:a.n_figs, 0].tolist()
            if a.save_figs and figs is None:
                figs = True
                save_overlays(os.path.join(a.save_figs, f"{T.replace('/', '_')}_seed{seed}.png"), x[:a.n_figs],
                              cams, p_first, [r[0] for r in rows])

        xs = torch.linspace(0, 1, S + 1)
        for name, _, _, cls in rows:
            curves = {k: torch.cat(v) for k, v in acc[name].items()}             # (n, S+1)
            auc = {k: torch.trapezoid(v, xs, dim=1).mean().item() for k, v in curves.items()}
            res = dict(acc=cls["acc"], conf=cls["conf"], ece=cls["ece"], f1=cls["f1"],
                       del_auc=auc["del"], ins_auc=auc["ins"], del_auc_rand=auc["del_rand"], ins_auc_rand=auc["ins_rand"],
                       delta_del=auc["del_rand"] - auc["del"], delta_ins=auc["ins"] - auc["ins_rand"],
                       del_auc_randmap=auc["del_randmap"], ins_auc_randmap=auc["ins_randmap"],
                       delta_del_map=auc["del_randmap"] - auc["del"], delta_ins_map=auc["ins"] - auc["ins_randmap"],
                       loc_n=n, loc_acc=extra[name]["correct"] / n, loc_p0=extra[name]["p0"] / n,
                       cam_zero_frac=extra[name]["cam_zero"] / n,
                       **{k: v for k, v in cls.items() if k not in ("acc", "conf", "ece", "f1")})
            R.log(f"{T}/wsil/{name}", seed, res)
            R.log(f"{T}/wsil_curves/{name}", seed,
                  {k: [round(float(t), 4) for t in v.mean(0)] for k, v in curves.items()})
        del rows, plain, adapt
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

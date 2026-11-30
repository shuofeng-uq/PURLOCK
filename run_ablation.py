"""Component ablation (Table "ablation", subtable a): remove one component at a time.

    python run_ablation.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/ablation.json --tag cifar10/resnet18

Variants: full | no_dr (S = I) | no_dual (only f_i released) | no_op (Q = I, reweighting only) | no_lr (full rank).
Per variant: authorized test accuracy, key-oblivious accuracy (plaintext model of the same variant applied to the
released features), and the learned-inversion error (decoder trained on public plaintext features, applied to the
released features; NMSE of the reconstructed test images, higher is better for the owner).
The cache must be built with --public ... --keep-images for the inversion column (otherwise it is skipped).
The layer and rank ablations (subtables b, c) are run_utility.py runs on different caches / --rank values.
"""
import argparse
import torch

from lib import DEV, Key, Results, TaskModule, common_args, evaluate, groups_for, load_cache, purify, train
from run_attacks import recon_metrics, train_decoder

VARIANTS = ["full", "no_dr", "no_dual", "no_op", "no_lr"]


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--tag", required=True)
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--dec-epochs", type=int, default=30)
    ap.add_argument("--dropout", type=float, default=0.0)
    a = ap.parse_args()

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    fe_tr, fi_tr, y_tr, fe_te, fi_te, y_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te", "y_te"))
    d_e, d_i, C = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1
    groups = groups_for(d_e, a.groups)
    R, kw = Results(a.out), dict(epochs=a.epochs, lr=a.lr, bs=a.bs)

    inv = "pub_x" in c and "x_te" in c
    if inv:
        D_both = train_decoder(c, a.dec_epochs, seed=0)
        c_fi = dict(c, pub_fe=torch.zeros_like(c["pub_fe"]))   # decoder for the f_i-only release
        D_fi = train_decoder(c_fi, a.dec_epochs, seed=0)

    for seed in a.seeds:
        for v in a.variants:
            key = Key(d_e, d_i, groups, seed=10_000 + seed, variant=v if v in ("no_dr", "no_op") else "full")
            oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)
            oe_te, oi_te = key.obfuscate(fe_te, fi_te)
            rank = None if v == "no_lr" else a.rank
            use_fe = v != "no_dual"
            torch.manual_seed(seed)
            m0 = TaskModule(d_e, d_i, C, rank, a.hidden, use_fe=use_fe, dropout=a.dropout).to(DEV)
            init = {k: t.clone() for k, t in m0.state_dict().items()}
            plain = train(m0, fe_tr, fi_tr, y_tr, seed=seed, **kw)
            m1 = TaskModule(d_e, d_i, C, rank, a.hidden, use_fe=use_fe, dropout=a.dropout).to(DEV)
            m1.load_state_dict(init)
            auth = train(purify(m1, key), oe_tr, oi_tr, y_tr, seed=seed, **kw)
            res = {"authorized_acc": evaluate(auth, oe_te, oi_te, y_te)["acc"],
                   "plain_acc": evaluate(plain, fe_te, fi_te, y_te)["acc"],
                   "key_oblivious_acc": evaluate(plain, oe_te, oi_te, y_te)["acc"]}
            if inv:
                if use_fe:
                    r = recon_metrics(D_both, oe_te, oi_te, c["x_te"])
                else:
                    r = recon_metrics(D_fi, torch.zeros_like(oe_te), oi_te, c["x_te"])
                res.update(inversion_nmse=r["nmse"], inversion_psnr=r["psnr"], inversion_ssim=r["ssim"])
            R.log(f"{a.tag}/ablation/{v}", seed, res)
            del oe_tr, oi_tr, oe_te, oi_te
            if DEV.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

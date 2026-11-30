"""Authorized utility of PURLOCK vs. non-protection on the same pipeline (Tables I, scalability, ablation l/r,
efficiency), five seeds, test split.

    python run_utility.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/utility.json --tag cifar10/resnet18
    python run_utility.py --cache cache/sst_bert_1_12.pt --out results/utility.json --tag sst/bert --rank 64 --epochs 20

"Non-protection" trains the same task module N_t on the plaintext features (f_e, f_i); PURLOCK trains the
purified copy of the same initialization on (f~_e, f~_i).  Each seed changes the key, the initialization and
the data order.  Timings (seconds): extract (N_f forward, from the cache), keygen, obfuscate, purify, train.
"""
import argparse, time
import torch

from lib import (DEV, Key, TaskModule, Results, common_args, evaluate, groups_for, load_cache, purify, timed, train)


def equivalence_check(c, a, seed, n=4000):
    """Exact-arithmetic check of Theorem 5: SGD+momentum trajectories coincide when S = I (float64)."""
    torch.set_default_dtype(torch.float64)
    try:
        fe, fi, y = c["fe_tr"][:n].double().to(DEV), c["fi_tr"][:n].double().to(DEV), c["y_tr"][:n].to(DEV)
        d_e, d_i = fe.size(1), fi.size(1)
        key = Key(d_e, d_i, groups_for(d_e, a.groups), 10_000 + seed, variant="no_dr", dtype=torch.float64)
        oe, oi = key.obfuscate(fe, fi)
        torch.manual_seed(seed)
        m = TaskModule(d_e, d_i, int(y.max()) + 1, a.rank, a.hidden).to(DEV)
        q = purify(m, key)
        gap0 = (m(fe, fi) - q(oe, oi)).abs().max().item()
        train(m, fe, fi, y, epochs=1, opt="sgd", lr=1e-2, bs=a.bs, seed=seed)
        train(q, oe, oi, y, epochs=1, opt="sgd", lr=1e-2, bs=a.bs, seed=seed)
        gap1 = (m(fe, fi) - q(oe, oi)).abs().max().item()
        scale = m(fe, fi).abs().max().item()
        return dict(init_gap=gap0, sgd1epoch_gap=gap1, logit_scale=scale)
    finally:
        torch.set_default_dtype(torch.float32)


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--tag", required=True, help="name prefix in the results file, e.g. cifar10/resnet18")
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--check-equivalence", action="store_true")
    ap.add_argument("--skip-plain", action="store_true", help="only PURLOCK (e.g. for rank sweeps)")
    a = ap.parse_args()

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    fe_tr, fi_tr, y_tr, fe_te, fi_te, y_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te", "y_te"))
    d_e, d_i, C = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1
    groups = groups_for(d_e, a.groups)
    R = Results(a.out)
    kw = dict(epochs=a.epochs, lr=a.lr, bs=a.bs, opt=a.opt)
    print(f"{a.tag}: d_e={d_e} d_i={d_i} classes={C} train={len(y_tr)} test={len(y_te)} device={DEV}", flush=True)

    for seed in a.seeds:
        torch.manual_seed(seed)
        m0 = TaskModule(d_e, d_i, C, a.rank, a.hidden, dropout=a.dropout).to(DEV)
        init = {k: v.clone() for k, v in m0.state_dict().items()}

        if not a.skip_plain:
            t = {"extract_s": c["meta"].get("extract_s", 0.0)}
            with timed(t, "train_s"):
                train(m0, fe_tr, fi_tr, y_tr, seed=seed, **kw)
            R.log(f"{a.tag}/plain/r{a.rank}", seed, {**evaluate(m0, fe_te, fi_te, y_te), **t})

        t = {"extract_s": c["meta"].get("extract_s", 0.0)}
        with timed(t, "keygen_s"):
            key = Key(d_e, d_i, groups, seed=10_000 + seed)
        with timed(t, "obfuscate_s"):
            oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)   # sigma fitted on the training split
            oe_te, oi_te = key.obfuscate(fe_te, fi_te)
        m1 = TaskModule(d_e, d_i, C, a.rank, a.hidden, dropout=a.dropout).to(DEV)
        m1.load_state_dict(init)
        with timed(t, "purify_s"):
            p = purify(m1, key)
        with timed(t, "train_s"):
            train(p, oe_tr, oi_tr, y_tr, seed=seed, **kw)
        R.log(f"{a.tag}/purlock/r{a.rank}", seed, {**evaluate(p, oe_te, oi_te, y_te), **t})
        del oe_tr, oi_tr, oe_te, oi_te, key

        if a.check_equivalence:
            R.log(f"{a.tag}/check/equivalence_fp64", seed, equivalence_check(c, a, seed))
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

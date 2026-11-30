"""Security evaluation (Table "security", its SVHN/SST versions in Supplementary E, Fig. label_budget).

    python run_security.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/security.json --tag cifar10 --seeds 0 1 2
    python run_security.py --cache cache/sst_bert_1_12.pt --out results/security.json --tag sst --rank 64 --seeds 0 1 2

Undeclared related task: CIFAR-10 -> vehicle vs animal; CIFAR-100 -> 20 coarse classes (y2);
other data sets have none and that block is skipped.  All metrics are on the test split.
"""
import argparse, copy
import torch
import torch.nn as nn

from lib import (DEV, Key, Linear2, MLP, NewHead, Results, TaskModule, binary_labels, common_args, evaluate,
                 groups_for, load_cache, purify, train)


def related_task(c, dataset):
    if "y2_tr" in c:
        return c["y2_tr"], c["y2_te"]
    if dataset == "cifar10":
        return binary_labels(c["y_tr"]), binary_labels(c["y_te"])
    return None, None


class NormOnly(nn.Module):
    """Predictor on (||f_e||, ||f_i||): by Theorem 4 it upper-bounds every key-oblivious model."""

    def __init__(self, mu, sd, num_out):
        super().__init__()
        self.register_buffer("mu", mu); self.register_buffer("sd", sd)
        self.net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, num_out))

    def forward(self, fe, fi):
        return self.net((torch.stack([fe.norm(dim=1), fi.norm(dim=1)], 1) - self.mu) / self.sd)


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kpa", type=int, nargs="*", default=[256, 1024, 2048])
    ap.add_argument("--budgets", type=int, nargs="*", default=[],
                    help="label budgets for Fig. label_budget, e.g. 20 100 500 2000 10000 50000")
    a = ap.parse_args()
    a.seeds = a.seeds if a.seeds != [0, 1, 2, 3, 4] else [0, 1, 2]

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    fe_tr, fi_tr, y_tr, fe_te, fi_te, y_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te", "y_te"))
    d_e, d_i, C = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1
    groups = groups_for(d_e, a.groups)
    yb_tr, yb_te = related_task(c, c["meta"]["dataset"])
    R = Results(a.out)
    kw = dict(epochs=a.epochs, lr=a.lr, bs=a.bs)
    T = a.tag

    for seed in a.seeds:
        key = Key(d_e, d_i, groups, seed=10_000 + seed)
        oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)
        oe_te, oi_te = key.obfuscate(fe_te, fi_te)

        # declared task: non-protection vs authorized (same initialization)
        torch.manual_seed(seed); m0 = TaskModule(d_e, d_i, C, a.rank, a.hidden)
        init = copy.deepcopy(m0.state_dict())
        plain = train(m0, fe_tr, fi_tr, y_tr, seed=seed, **kw)
        R.log(f"{T}/declared/plain", seed, evaluate(plain, fe_te, fi_te, y_te))
        m1 = TaskModule(d_e, d_i, C, a.rank, a.hidden); m1.load_state_dict(init)
        auth = train(purify(m1.to(DEV), key), oe_tr, oi_tr, y_tr, seed=seed, **kw)
        R.log(f"{T}/declared/authorized", seed, evaluate(auth, oe_te, oi_te, y_te))

        # key-oblivious
        R.log(f"{T}/key_oblivious/plain_model_on_obf", seed, evaluate(plain, oe_te, oi_te, y_te))
        n_tr = torch.stack([fe_tr.norm(dim=1), fi_tr.norm(dim=1)], 1)
        torch.manual_seed(seed + 900)
        no = train(NormOnly(n_tr.mean(0), n_tr.std(0), C), fe_tr, fi_tr, y_tr, seed=seed, **kw)
        R.log(f"{T}/key_oblivious/norm_only_bound", seed, evaluate(no, fe_te, fi_te, y_te))

        # adaptive, with all labels
        torch.manual_seed(seed + 100)
        R.log(f"{T}/adaptive/same_arch_scratch", seed, evaluate(
            train(TaskModule(d_e, d_i, C, a.rank, a.hidden), oe_tr, oi_tr, y_tr, seed=seed, **kw), oe_te, oi_te, y_te))
        for name, mk in [("only_fe_mlp", lambda: MLP(d_e, C, which="fe")), ("only_fi_mlp", lambda: MLP(d_i, C, which="fi")),
                         ("linear_probe", lambda: Linear2(d_e, d_i, C))]:
            torch.manual_seed(seed + 200)
            R.log(f"{T}/adaptive/{name}", seed, evaluate(train(mk(), oe_tr, oi_tr, y_tr, seed=seed, **kw), oe_te, oi_te, y_te))
            torch.manual_seed(seed + 200)
            R.log(f"{T}/plain/{name}", seed, evaluate(train(mk(), fe_tr, fi_tr, y_tr, seed=seed, **kw), fe_te, fi_te, y_te))

        # undeclared related task
        if yb_tr is not None:
            C2 = int(yb_tr.max()) + 1
            torch.manual_seed(seed + 500)
            R.log(f"{T}/related/plain", seed, evaluate(
                train(TaskModule(d_e, d_i, C2, a.rank, a.hidden), fe_tr, fi_tr, yb_tr, seed=seed, **kw), fe_te, fi_te, yb_te))
            torch.manual_seed(seed + 600)
            R.log(f"{T}/related/adaptive_scratch", seed, evaluate(
                train(TaskModule(d_e, d_i, C2, a.rank, a.hidden), oe_tr, oi_tr, yb_tr, seed=seed, **kw), oe_te, oi_te, yb_te))
            torch.manual_seed(seed + 700)
            hr = NewHead(copy.deepcopy(auth), C2).to(DEV)
            for p in hr.body_model.parameters():
                p.requires_grad_(False)
            R.log(f"{T}/related/head_replace_frozen", seed, evaluate(
                train(hr, oe_tr, oi_tr, yb_tr, seed=seed, params=list(hr.head.parameters()), **kw), oe_te, oi_te, yb_te))
            torch.manual_seed(seed + 800)
            hf = NewHead(copy.deepcopy(auth), C2).to(DEV)
            R.log(f"{T}/related/head_replace_finetune", seed, evaluate(
                train(hf, oe_tr, oi_tr, yb_tr, seed=seed, **kw), oe_te, oi_te, yb_te))

            # label budget (Fig. label_budget)
            for k in a.budgets:
                idx = torch.randperm(len(yb_tr), generator=torch.Generator().manual_seed(seed + k))[:k].to(fe_tr.device)
                ep = max(a.epochs, min(200, a.epochs * len(yb_tr) // (k * 4)))
                res = {}
                torch.manual_seed(seed)
                res["plain"] = evaluate(train(TaskModule(d_e, d_i, C2, a.rank, a.hidden), fe_tr[idx], fi_tr[idx], yb_tr[idx],
                                              epochs=ep, lr=a.lr, bs=a.bs, seed=seed), fe_te, fi_te, yb_te)["acc"]
                torch.manual_seed(seed)
                res["obf_scratch"] = evaluate(train(TaskModule(d_e, d_i, C2, a.rank, a.hidden), oe_tr[idx], oi_tr[idx], yb_tr[idx],
                                                    epochs=ep, lr=a.lr, bs=a.bs, seed=seed), oe_te, oi_te, yb_te)["acc"]
                torch.manual_seed(seed)
                h = NewHead(copy.deepcopy(auth), C2).to(DEV)
                for p in h.body_model.parameters():
                    p.requires_grad_(False)
                res["head_replace"] = evaluate(train(h, oe_tr[idx], oi_tr[idx], yb_tr[idx], epochs=ep, lr=a.lr, bs=a.bs, seed=seed,
                                                     params=list(h.head.parameters())), oe_te, oi_te, yb_te)["acc"]
                R.log(f"{T}/label_budget/{k}", seed, res)

        # known-plaintext attack on Q_i with k pairs (min-norm least squares)
        for k in a.kpa:
            if k > len(fi_tr):
                continue
            idx = torch.randperm(fi_tr.size(0), generator=torch.Generator().manual_seed(seed))[:k].to(fi_tr.device)
            Qh = torch.linalg.lstsq(fi_tr[idx].to(DEV), oi_tr[idx].to(DEV)).solution
            rec = oi_te.to(DEV) @ Qh.T
            f = fi_te.to(DEV)
            R.log(f"{T}/kpa/k{k}", seed, {"rel_err": ((rec - f).norm(dim=1) / f.norm(dim=1)).mean().item()})

        # dimension reweighting: a purely data-derived sigma is readable from the released features
        k0 = Key(d_e, d_i, groups, seed=10_000 + seed)
        k0.rho = torch.ones_like(k0.rho)
        ob0, _ = k0.obfuscate(fe_tr, fi_tr)
        s0 = ob0.view(ob0.size(0), groups, -1).std(dim=(0, 2)).sqrt()
        s1 = oe_tr.view(oe_tr.size(0), groups, -1).std(dim=(0, 2)).sqrt()
        tgt = key.sigma * key.rho
        R.log(f"{T}/sigma_recovery", seed, {"data_only_sigma": ((s0.to(DEV) - k0.sigma).abs() / k0.sigma).max().item(),
                                            "secret_sigma": ((s1.to(DEV) - tgt).abs() / tgt).mean().item()})
        del oe_tr, oi_tr, oe_te, oi_te, ob0
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

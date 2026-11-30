"""DP-SGD vs. PURLOCK vs. non-protection: utility and membership inference (Supplementary F), three seeds.

    python run_dp.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/dp.json --tag cifar10/resnet18
    python run_dp.py --cache cache/cifar10_resnet18_l1_l2.pt --out results/dp.json --tag cifar10/resnet18 \
        --eps 1 3 8 --delta 1e-5 --max-grad-norm 1.0 --seeds 0 1 2

Per seed, from one initialization of the task module N_t (lib.TaskModule):
  * plain    : N_t trained on the plaintext features (f_e, f_i) with lib.train, as in run_utility.py;
  * purlock  : the purified copy of the same init trained on (f~_e, f~_i), as in run_utility.py;
  * dpsgd_eps: the same init trained on the plaintext features with Opacus (PrivacyEngine.make_private_with_epsilon,
               Poisson sampling, flat clipping at --max-grad-norm, RDP accountant), same epochs; the achieved
               epsilon (accountant, at --delta) and the noise multiplier are logged as eps_spent / noise_mult.
Each model gets lib.evaluate on the test split plus a loss-threshold membership-inference attack (Yeom et al. 2018):
per-sample cross-entropy on N random training members vs N random test non-members, N = min(10000, #test, #train),
score = -loss, reported as ROC AUC (mia_auc) and best threshold advantage max(TPR-FPR) (mia_adv); train_acc /
mia_gap are the members' accuracy and the mean non-member minus member loss.  For PURLOCK the attack queries the
purified model on obfuscated features (the processor's view).  train_s is the training wall time.

Per-sample gradients: Opacus "hooks" mode. nn.Linear (L_i2) uses Opacus' native grad sampler; lib.LowRankLinear
(raw nn.Parameters V, U, b) has none, so Opacus computes its per-sample gradients with its functorch (torch.func vmap)
fallback (checked against per-example autograd: max abs error 7e-7).  The DP model is therefore exactly
lib.TaskModule.  By default the DP optimizer is Adam with the same lr/batch size as the other two (DP-Adam: the
Opacus clipping+noise mechanism wrapped around Adam); use --dp-opt sgd --dp-lr ... --dp-bs ... for plain (momentum)
DP-SGD.  The expected Poisson batch size is --dp-bs.
--subset K keeps the first K training samples (smoke tests).
"""
import argparse, warnings
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", message="Full backward hook is firing")  # inputs are data, not parameters

from lib import (DEV, Key, TaskModule, Results, common_args, evaluate, groups_for, load_cache, logits_of, purify,
                 timed, train)


class Batched(torch.utils.data.Dataset):
    """(fe, fi, y) dataset that gathers a whole batch with one indexing op (DataLoader uses __getitems__)."""

    def __init__(self, *tensors):
        self.t = tensors

    def __len__(self):
        return self.t[0].size(0)

    def __getitem__(self, i):
        return tuple(t[i] for t in self.t)

    def __getitems__(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long, device=self.t[0].device)
        return tuple(t[idx] for t in self.t)


def train_dp(model, fe, fi, y, eps, delta, max_grad_norm, epochs, lr, bs, opt, seed, loss="ce"):
    from opacus import PrivacyEngine
    model.to(DEV).train()
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(Batched(fe, fi, y), batch_size=bs, shuffle=True, generator=g,
                                         collate_fn=lambda b: b)
    o = (torch.optim.Adam(model.parameters(), lr=lr) if opt == "adam"
         else torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")    # secure-RNG notice (experiments only)
        pe = PrivacyEngine(accountant="rdp")
        gm, o, loader = pe.make_private_with_epsilon(
            module=model, optimizer=o, data_loader=loader, target_epsilon=eps, target_delta=delta,
            epochs=epochs, max_grad_norm=max_grad_norm, poisson_sampling=True, grad_sample_mode="hooks",
            noise_generator=torch.Generator(device=DEV).manual_seed(seed))
    for _ in range(epochs):
        for xe, xi, yy in loader:
            out = gm(xe.to(DEV), xi.to(DEV))
            l = F.cross_entropy(out, yy.to(DEV)) if loss == "ce" else F.mse_loss(out.squeeze(-1), yy.to(DEV))
            o.zero_grad(set_to_none=True)
            l.backward()
            o.step()
    info = dict(eps_target=float(eps), eps_spent=float(pe.get_epsilon(delta)), delta=float(delta),
                noise_mult=float(o.noise_multiplier), sample_rate=float(1 / len(loader)), steps=epochs * len(loader))
    return gm.to_standard_module().eval(), info


@torch.no_grad()
def mia(model, fe_in, fi_in, y_in, fe_out, fi_out, y_out):
    """Loss-threshold membership inference (Yeom et al.): members = label 1, score = -CE."""
    l_in = F.cross_entropy(logits_of(model, fe_in, fi_in), y_in.to(DEV), reduction="none")
    l_out = F.cross_entropy(logits_of(model, fe_out, fi_out), y_out.to(DEV), reduction="none")
    score = -torch.cat([l_in, l_out]).cpu().numpy()
    lab = np.r_[np.ones(len(l_in)), np.zeros(len(l_out))]
    fpr, tpr, _ = roc_curve(lab, score)
    tr_acc = (logits_of(model, fe_in, fi_in).argmax(1) == y_in.to(DEV)).float().mean().item()
    return dict(mia_auc=float(roc_auc_score(lab, score)), mia_adv=float((tpr - fpr).max()),
                mia_gap=(l_out.mean() - l_in.mean()).item(), train_acc=tr_acc)


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.set_defaults(seeds=[0, 1, 2])
    ap.add_argument("--tag", required=True, help="name prefix in the results file, e.g. cifar10/resnet18")
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 8])
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--dp-opt", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--dp-lr", type=float, default=None, help="DP learning rate (default: --lr)")
    ap.add_argument("--dp-bs", type=int, default=None, help="expected Poisson batch size (default: --bs)")
    ap.add_argument("--mia-n", type=int, default=10000, help="members = non-members = min(this, #test, #train)")
    ap.add_argument("--subset", type=int, default=None, help="use only the first K training samples")
    ap.add_argument("--skip-dp", action="store_true")
    a = ap.parse_args()

    c = load_cache(a.cache, "cpu" if a.data_on_cpu else DEV)
    fe_tr, fi_tr, y_tr, fe_te, fi_te, y_te = (c[k] for k in ("fe_tr", "fi_tr", "y_tr", "fe_te", "fi_te", "y_te"))
    if a.subset:
        fe_tr, fi_tr, y_tr = fe_tr[:a.subset], fi_tr[:a.subset], y_tr[:a.subset]
    d_e, d_i, C, n = fe_tr.size(1), fi_tr.size(1), int(y_tr.max()) + 1, y_tr.size(0)
    groups = groups_for(d_e, a.groups)
    R = Results(a.out)
    kw = dict(epochs=a.epochs, lr=a.lr, bs=a.bs, opt="adam")
    N = min(a.mia_n, len(y_te), n)
    print(f"{a.tag}: d_e={d_e} d_i={d_i} classes={C} train={n} test={len(y_te)} mia_n={N} device={DEV}", flush=True)

    for seed in a.seeds:
        g = torch.Generator().manual_seed(50_000 + seed)
        i_in = torch.randperm(n, generator=g)[:N].to(fe_tr.device)
        i_out = torch.randperm(len(y_te), generator=g)[:N].to(fe_te.device)
        torch.manual_seed(seed)
        m0 = TaskModule(d_e, d_i, C, a.rank, a.hidden).to(DEV)
        init = {k: v.clone() for k, v in m0.state_dict().items()}

        # (a) non-protection
        t = {}
        with timed(t, "train_s"):
            train(m0, fe_tr, fi_tr, y_tr, seed=seed, **kw)
        R.log(f"{a.tag}/plain/r{a.rank}", seed, {**evaluate(m0, fe_te, fi_te, y_te), **t,
              **mia(m0, fe_tr[i_in], fi_tr[i_in], y_tr[i_in], fe_te[i_out], fi_te[i_out], y_te[i_out])})
        del m0

        # (b) PURLOCK
        t = {}
        key = Key(d_e, d_i, groups, seed=10_000 + seed)
        oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)   # sigma fitted on the training split
        oe_te, oi_te = key.obfuscate(fe_te, fi_te)
        m1 = TaskModule(d_e, d_i, C, a.rank, a.hidden).to(DEV)
        m1.load_state_dict(init)
        p = purify(m1, key)
        with timed(t, "train_s"):
            train(p, oe_tr, oi_tr, y_tr, seed=seed, **kw)
        R.log(f"{a.tag}/purlock/r{a.rank}", seed, {**evaluate(p, oe_te, oi_te, y_te), **t,
              **mia(p, oe_tr[i_in], oi_tr[i_in], y_tr[i_in], oe_te[i_out], oi_te[i_out], y_te[i_out])})
        del oe_tr, oi_tr, oe_te, oi_te, key, p, m1

        # (c) DP-SGD on plaintext features
        for eps in ([] if a.skip_dp else a.eps):
            t = {}
            torch.manual_seed(seed)
            m2 = TaskModule(d_e, d_i, C, a.rank, a.hidden).to(DEV)
            m2.load_state_dict(init)
            with timed(t, "train_s"):
                m2, info = train_dp(m2, fe_tr, fi_tr, y_tr, eps, a.delta, a.max_grad_norm, a.epochs,
                                    a.dp_lr or a.lr, a.dp_bs or a.bs, a.dp_opt, seed)
            R.log(f"{a.tag}/dpsgd_eps{eps:g}/r{a.rank}", seed, {**evaluate(m2, fe_te, fi_te, y_te), **t, **info,
                  "dp_opt": a.dp_opt, "dp_lr": a.dp_lr or a.lr, "max_grad_norm": a.max_grad_norm,
                  **mia(m2, fe_tr[i_in], fi_tr[i_in], y_tr[i_in], fe_te[i_out], fi_te[i_out], y_te[i_out])})
            del m2
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

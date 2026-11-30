"""Summarize results/*.json: mean +- std over seeds for every run, Welch p-values, and LaTeX rows for the paper.

    python make_tables.py --results results --out results/summary.md

The LaTeX rows follow the column order of the paper's tables (a missing value prints as \\tbd{}).
Times: PT = feature extraction + key generation + obfuscation + purification (non-protection: extraction only),
ET = training, TT = PT + ET.
"""
import argparse, glob, json, os
import numpy as np

from lib import mean_std, welch_p


def load(results_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        R = json.load(open(f))
        for name, seeds in R.get("runs", {}).items():
            runs.setdefault(name, {}).update(seeds)
    return runs


def vals(runs, name, metric):
    return [v[metric] for v in runs.get(name, {}).values() if metric in v and v[metric] is not None]


def fmt(runs, name, metric, digits=3, std=False):
    xs = vals(runs, name, metric)
    if not xs:
        return r"\tbd{}"
    m, s = mean_std(xs)
    return f"{m:.{digits}f}" + (f"$\\pm${s:.{digits}f}" if std else "")


def times(runs, name, purlock):
    rs = list(runs.get(name, {}).values())
    if not rs:
        return [r"\tbd{}"] * 3
    pt = np.mean([r.get("extract_s", 0) + (r.get("keygen_s", 0) + r.get("obfuscate_s", 0) + r.get("purify_s", 0)
                                           if purlock else 0) for r in rs])
    et = np.mean([r["train_s"] for r in rs])
    return [f"{pt:.1f}", f"{et:.1f}", f"{pt + et:.1f}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/summary.md")
    ap.add_argument("--rank-image", type=int, default=32)
    ap.add_argument("--rank-text", type=int, default=64)
    a = ap.parse_args()
    runs = load(a.results)
    L = ["# Results summary", "", "## All runs (mean ± std over seeds)", "",
         "| run | n | metric | mean ± std |", "|---|---|---|---|"]
    for name in sorted(runs):
        seeds = runs[name]
        metrics = sorted({k for v in seeds.values() for k, x in v.items() if isinstance(x, (int, float))})
        for m in metrics:
            xs = vals(runs, name, m)
            mu, sd = mean_std(xs)
            L.append(f"| {name} | {len(xs)} | {m} | {mu:.4f} ± {sd:.4f} |")

    # Welch t-tests: PURLOCK vs non-protection for every utility tag
    L += ["", "## PURLOCK vs non-protection (Welch's t-test on accuracy)", "", "| tag | plain | purlock | p |", "|---|---|---|---|"]
    for name in sorted(runs):
        if "/plain/r" in name:
            other = name.replace("/plain/", "/purlock/")
            if other in runs:
                a_, b_ = vals(runs, name, "acc"), vals(runs, other, "acc")
                L.append(f"| {name.rsplit('/plain', 1)[0]} ({name.rsplit('/', 1)[1]}) | {np.mean(a_):.4f} | {np.mean(b_):.4f} | {welch_p(a_, b_):.3g} |")

    ri, rt = a.rank_image, a.rank_text
    tex = []
    # Table I
    cols = [("cifar10/resnet18", ri), ("svhn/resnet18", ri), ("sst/bert", rt), ("imdb/bert", rt)]
    for row, kind in (("Non-protection", "plain"), (r"\textbf{\codename~(Ours)}", "purlock")):
        cells = [f"{fmt(runs, f'{t}/{kind}/r{r}', 'acc')} & {fmt(runs, f'{t}/{kind}/r{r}', 'f1')}" for t, r in cols]
        tex.append(f"% Table I ({kind})\n{row} & {cells[0]} && {cells[1]} &&& {cells[2]} && {cells[3]} \\\\")
    # Table I efficiency
    for row, kind in (("Non-protection", "plain"), (r"\textbf{\codename~(Ours)}", "purlock")):
        cells = [" & ".join(times(runs, f"{t}/{kind}/r{r}", kind == "purlock")) for t, r in cols]
        tex.append(f"% Efficiency table ({kind}; PT ET TT)\n{row} & {cells[0]} && {cells[1]} &&& {cells[2]} && {cells[3]} \\\\")
    # Scalability
    sc = [("cifar10/tinycnn", ri), ("cifar10/resnet18", ri), ("sst/distilbert", rt), ("sst/t5", rt)]
    for row, kind in (("Non-protection", "plain"), (r"\textbf{\codename}", "purlock")):
        eff = " & ".join(f"{fmt(runs, f'{t}/{kind}/r{r}', 'acc')} & {fmt(runs, f'{t}/{kind}/r{r}', 'f1')}" for t, r in sc)
        tim = " & ".join(" & ".join(times(runs, f"{t}/{kind}/r{r}", kind == "purlock")) for t, r in sc)
        tex.append(f"% Scalability effectiveness ({kind})\n{row} & {eff} \\\\")
        tex.append(f"% Scalability efficiency ({kind})\n{row} & {tim} \\\\")
    # Ablation (a)
    ab = ["full", "no_dr", "no_dual", "no_op", "no_lr"]
    for label, m in (("Authorized acc.~$\\uparrow$", "authorized_acc"), ("Key-oblivious acc.~$\\downarrow$", "key_oblivious_acc"),
                     ("Inversion error~$\\uparrow$", "inversion_nmse")):
        tex.append(f"% Ablation (a)\n{label} & " + " & ".join(fmt(runs, f"cifar10/resnet18/ablation/{v}", m) for v in ab) + " \\\\")
    # Ablation (b) layers and (c) ranks: tags cifar10/resnet18_fi{2,3,4}, sst/bert_fi{12,11,10}; ranks r16/32/64, r32/64/128
    lay = [("cifar10/resnet18_fi4", ri), ("cifar10/resnet18_fi3", ri), ("cifar10/resnet18", ri),
           ("sst/bert", rt), ("sst/bert_fi11", rt), ("sst/bert_fi10", rt)]
    rk = [("cifar10/resnet18", 16), ("cifar10/resnet18", 32), ("cifar10/resnet18", 64),
          ("sst/bert", 32), ("sst/bert", 64), ("sst/bert", 128)]
    for nm, spec in (("Ablation (b) layers", lay), ("Ablation (c) ranks", rk)):
        for label, m in (("Acc.", "acc"), ("F1", "f1")):
            tex.append(f"% {nm}\n{label} & " + " & ".join(fmt(runs, f"{t}/purlock/r{r}", m) for t, r in spec) + " \\\\")
        tex.append(f"% {nm}\nTT~(s) & " + " & ".join(times(runs, f"{t}/purlock/r{r}", True)[2] for t, r in spec) + " \\\\")
    # Security table
    sec = [("Non-protection", "declared/plain"), ("Authorized", "declared/authorized"),
           ("Plaintext model", "key_oblivious/plain_model_on_obf"), ("Norm-only bound", "key_oblivious/norm_only_bound"),
           ("Same arch.", "adaptive/same_arch_scratch"), ("Only f_e", "adaptive/only_fe_mlp"),
           ("Only f_i", "adaptive/only_fi_mlp"), ("Linear probe", "adaptive/linear_probe"),
           ("Related non-protection", "related/plain"), ("Related adaptive", "related/adaptive_scratch"),
           ("Head repl. frozen", "related/head_replace_frozen"), ("Head repl. fine-tuned", "related/head_replace_finetune")]
    for ds in ("cifar10", "svhn", "sst"):
        if not any(n.startswith(ds + "/declared") for n in runs):
            continue
        for label, n in sec:
            name = f"{ds}/{n}"
            if name in runs:
                tex.append(f"% Security {ds}: {label}\n& & {fmt(runs, name, 'acc', std=True)} & {fmt(runs, name, 'conf')} & {fmt(runs, name, 'ece')} \\\\")

    # Projection attack: PSNR / SSIM / NMSE per exposed-projection set
    pr = [n for n in sorted(runs) if "/projection/" in n]
    for n in pr:
        d = vals(runs, n, "d_exposed")
        tex.append(f"% Projection attack {n} (dims {int(d[0]) if d else '?'}): PSNR & SSIM & NMSE\n"
                   f"{n.rsplit('/', 1)[1]} & {fmt(runs, n, 'psnr', 1, std=True)} & {fmt(runs, n, 'ssim', 3, std=True)} & {fmt(runs, n, 'nmse', 2, std=True)} \\\\")

    L += ["", "## LaTeX rows", "", "```latex", *tex, "```"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {a.out} ({len(runs)} runs)")


if __name__ == "__main__":
    main()

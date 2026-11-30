"""Redraw the four generalization figures (figs/{rnn,lstm}_nmse.pdf and figs/{rnn,lstm}_time.pdf) from
run_timeseries.py results, in the style of the paper's figures.

    python make_ts_figs.py --results results/timeseries_ret.json --out figs
    python make_ts_figs.py --results results/timeseries_ret.json --suffix _level ...   # the --target level runs

Bars: Non-Pro. (plain), DP-Adam (dpsgd_eps1), AlgoSpec, PurLock (purlock); mean over seeds.  Time figure: PT (bottom segment)
and TT (full height), log10 scale, PT = extraction (+ key generation, obfuscation, purification for PurLock),
TT = PT + training.  AlgoSpec is not re-run: its bar uses the numbers reported in the paper
(--no-algospec leaves it out).  The bars show mse_price (MSE in price units), so that all bars are on the same scale
(reference Non-Pro.: LSTM 7.01, RNN 6.94; the script prints both for a check).
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
ROWS = [("plain", "Non-Pro."), ("dpsgd_eps1", "DP-Adam"), ("algospec", "AlgoSpec"), ("purlock", "PurLock")]
# AlgoSpec and reference non-protection numbers as reported in the paper: NMSE, PT, TT
ALGOSPEC = {"lstm": (12.2849, 112.43, 522.32), "rnn": (13.1824, 98.67, 322.37)}
ORIG_PLAIN_NMSE = {"lstm": 7.0104, "rnn": 6.9353}


def mean(runs, name, key):
    if key == "mse_price":      # older result files have no mse_price; it is rmse^2
        return float(np.mean([v["rmse"] ** 2 for v in runs[name].values()]))
    return float(np.mean([v[key] for v in runs[name].values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/timeseries_ret.json")
    ap.add_argument("--tag", default="aapl")
    ap.add_argument("--suffix", default="", help="'' for --target return, '_level' for --target level")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--no-algospec", action="store_true")
    a = ap.parse_args()
    R = json.load(open(a.results))
    runs, cfg = R["runs"], R["config"]
    os.makedirs(a.out, exist_ok=True)
    for arch in ("rnn", "lstm"):
        base = f"{a.tag}/{arch}{a.suffix}"
        rows = [(lab, f"{base}/{k}") for k, lab in ROWS
                if f"{base}/{k}" in runs or (k == "algospec" and not a.no_algospec)]
        if len(rows) <= (0 if a.no_algospec else 1):
            print(f"skip {base}: no runs")
            continue
        labels = [r[0] for r in rows]
        x = np.arange(len(rows))
        cols = ["#08519c", "#2171b5", "#4292c6", "#6baed6"] if len(rows) == 4 else ["#08519c", "#2171b5", "#6baed6"][:len(rows)]

        algo = ALGOSPEC[arch]
        nmse = [algo[0] if l == "AlgoSpec" else mean(runs, n, "mse_price") for l, n in rows]
        fig, ax = plt.subplots(figsize=(4, 1.5))
        bars = ax.bar(x, nmse, width=0.7, color=cols, alpha=0.8)
        top = max(nmse) * 1.35
        ax.set_ylim(0, top)
        ax.set_ylabel("NMSE", fontsize=16, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12, rotation=15)
        ax.tick_params(axis="y", labelsize=11)
        for r, v in zip(bars, nmse):
            ax.annotate(f"{v:.3g}", (r.get_x() + r.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, f"{arch}_nmse.pdf"), bbox_inches="tight")
        plt.close(fig)

        ext = cfg.get(base, {}).get("extract_s", 0.0)
        pt = [algo[1] if l == "AlgoSpec" else ext + mean(runs, n, "pt_s") for l, n in rows]
        tt = [algo[2] if l == "AlgoSpec" else p + mean(runs, n, "et_s") for p, (l, n) in zip(pt, rows)]
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.bar(x, tt, 0.6, color=(["#99d8c9", "#ccece6", "#a6bddb", "#c7e9c0"] if len(rows) == 4 else ["#99d8c9", "#ccece6", "#c7e9c0"][:len(rows)]), alpha=0.75, label="TT")
        ax.bar(x, pt, 0.6, color=cols, alpha=0.8, label="PT")
        ax.set_yscale("log")
        ax.set_ylabel("Time(s)\n(Log scale)", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12, rotation=15)
        for xi, v, p in zip(x, tt, pt):     # TT above the bar, PT above its segment (no legend, as in plot_time.py)
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=11)
            ax.annotate(f"{p:.2f}", (xi, p), xytext=(0, 1), textcoords="offset points", ha="center", va="bottom",
                        fontsize=9)
        ax.set_ylim(min(pt) / 3, max(tt) * 8)
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, f"{arch}_time.pdf"), bbox_inches="tight")
        plt.close(fig)
        print(f"{base}: " + ", ".join(f"{l} NMSE {v:.4g} TT {t:.2f}s" for l, v, t in zip(labels, nmse, tt))
              + f" | persistence {cfg.get(base, {}).get('naive_rmse', float('nan')) ** 2:.4g}"
              + f" | reference Non-Pro. {ORIG_PLAIN_NMSE[arch]}")


if __name__ == "__main__":
    main()

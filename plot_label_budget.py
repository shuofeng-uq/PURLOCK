"""Plot the label-budget curves (Fig. 3): python plot_label_budget.py results/label_budget_gpu.json figs/label_budget.pdf"""
import json, sys, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, dst = sys.argv[1], sys.argv[2]
R = json.load(open(src))
ks = sorted(int(k) for k in R)
series = [("plain", "Non-protection, from scratch", "#2a78d6", "o", "-"),
          ("obf_scratch", "PurLock, adaptive from scratch", "#eb6834", "s", "--"),
          ("head_replace", "PurLock, head replacement", "#1baf7a", "^", "-.")]
fig, ax = plt.subplots(figsize=(3.4, 2.3))
for key, label, color, marker, ls in series:
    m = [st.mean(R[str(k)][s][key] for s in R[str(k)]) for k in ks]
    ax.plot(ks, m, color=color, marker=marker, ls=ls, lw=1.5, ms=4.5, label=label)
ax.set_xscale("log")
ax.set_xlabel("Labeled owner samples held by the adversary", fontsize=8)
ax.set_ylabel("Test accuracy", fontsize=8)
ax.tick_params(labelsize=7, colors="#555555")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#999999")
ax.grid(axis="y", color="#e5e5e5", lw=0.6)
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(dst)
print("saved", dst)

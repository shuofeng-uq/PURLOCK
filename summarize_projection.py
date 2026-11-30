"""Print mean +- std per run of results/projection_attack.json.  python summarize_projection.py results/projection_attack.json"""
import json, sys, statistics as st
R = json.load(open(sys.argv[1]))["runs"]
print(f"{'run':40s} {'n':>2s} {'dims':>5s} {'PSNR':>12s} {'SSIM':>14s} {'NMSE':>14s}  transcript_diff / scale")
for name, seeds in R.items():
    vals = list(seeds.values())
    def ms(k):
        xs = [v[k] for v in vals if k in v]
        return (st.mean(xs), st.pstdev(xs) if len(xs) > 1 else 0.0) if xs else (float("nan"), 0.0)
    p, s, n = ms("psnr"), ms("ssim"), ms("nmse")
    td = [v.get("transcript_max_abs_diff") for v in vals if "transcript_max_abs_diff" in v]
    sc = [v.get("projection_scale") for v in vals if "projection_scale" in v]
    extra = f"{td[0]:.2e} / {sc[0]:.3g}" if td else ""
    print(f"{name:40s} {len(vals):2d} {vals[0].get('d_exposed', ''):>5} {p[0]:6.1f}+-{p[1]:4.1f} {s[0]:7.3f}+-{s[1]:5.3f} {n[0]:7.3f}+-{n[1]:5.3f}  {extra}")

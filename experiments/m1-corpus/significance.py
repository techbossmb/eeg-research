"""Paired significance for the per-dataset baselines (results/baselines.json, v4).
Per dataset and hidden-channel level (1 / ~20% / ~50%): per-subject score = mean r over masks; paired
difference between two methods per subject -> dataset mean difference with a 95% bootstrap CI over
subjects (2,000 resamples). Across datasets: Wilcoxon signed-rank on dataset mean differences, by
montage density (<24, 24-69, >=70 channels). Also: how often each method is best, and chosen alphas.
Output: results/significance.json + printed tables."""
import json, numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon
R = json.load(open("results/baselines.json")); R = {k: v for k, v in R.items() if "subj_rows" in v}
M = ["spline", "ridge", "ridge_cv", "ridge_spline"]
LEV = ["1", "20%", "50%"]
rng = np.random.default_rng(0)
dens = lambda c: "<24" if c < 24 else ("24-69" if c < 70 else ">=70")
per = {}                                   # per[ds][lev][meth] = {subj: score}
for ds, v in R.items():
    ks = v["ks"]; lv = {ks[0]: "1", ks[-1]: "50%"}
    if len(ks) == 3: lv[ks[1]] = "20%"
    acc = defaultdict(lambda: defaultdict(list))
    for meth, fi, k, mi, s, r in v["subj_rows"]:
        if k in lv: acc[(lv[k], meth)][s].append(r)
    per[ds] = {}
    for (l, meth), d in acc.items():
        per[ds].setdefault(l, {})[meth] = {s: float(np.mean(x)) for s, x in d.items()}
def diff(ds, l, a, b):
    A, B = per[ds][l][a], per[ds][l][b]; ss = sorted(set(A) & set(B))
    d = np.array([A[s] - B[s] for s in ss]); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
out = {"pairs": {}, "means": {}, "best": {}}
pairs = [("ridge", "spline"), ("ridge_cv", "spline"), ("ridge_spline", "spline"), ("ridge_spline", "ridge_cv"), ("ridge_cv", "ridge")]
groups = ["<24", "24-69", ">=70", "all"]
for l in LEV:
    print(f"\n=== hidden: {l} ===")
    print(f"{'group':7s} {'n':>3s} " + " ".join(f"{m:>12s}" for m in M))
    for gname in groups:
        dss = [d for d in R if l in per[d] and (gname == "all" or dens(R[d]["n_chans"]) == gname)]
        if not dss: continue
        means = {m: float(np.mean([np.mean(list(per[d][l][m].values())) for d in dss])) for m in M}
        out["means"][f"{l}|{gname}"] = {"n": len(dss), **means}
        print(f"{gname:7s} {len(dss):3d} " + " ".join(f"{means[m]:12.3f}" for m in M))
    for a, b in pairs:
        for gname in groups:
            dss = [d for d in R if l in per[d] and (gname == "all" or dens(R[d]["n_chans"]) == gname)]
            if len(dss) < 3: continue
            ds_d = [diff(d, l, a, b) for d in dss]; m = np.array([x[0] for x in ds_d])
            sig_pos = sum(1 for x in ds_d if x[1] > 0); sig_neg = sum(1 for x in ds_d if x[2] < 0)
            p = float(wilcoxon(m).pvalue) if np.any(m != 0) else 1.0
            out["pairs"][f"{l}|{a}-{b}|{gname}"] = {"n": len(dss), "mean_diff": float(m.mean()), "median_diff": float(np.median(m)),
                                                   "wins": int((m > 0).sum()), "ci_above0": sig_pos, "ci_below0": sig_neg, "wilcoxon_p": p}
            print(f"  {a:>12s} - {b:<9s} {gname:6s} n={len(dss):2d}  mean {m.mean():+.3f}  wins {int((m>0).sum()):2d}/{len(dss):2d}  "
                  f"CI>0 in {sig_pos:2d}, CI<0 in {sig_neg:2d}  Wilcoxon p={p:.2g}")
al = [a for v in R.values() for a in v.get("alphas", [])]
out["alpha_ridge_cv"] = {str(x): int(sum(1 for a in al if a[3] == x)) for x in sorted({a[3] for a in al})}
out["alpha_ridge_spline"] = {str(x): int(sum(1 for a in al if a[4] == x)) for x in sorted({a[4] for a in al})}
print("\nchosen alpha (ridge_cv):", out["alpha_ridge_cv"]); print("chosen alpha (ridge_spline):", out["alpha_ridge_spline"])
json.dump(out, open("results/significance.json", "w"), indent=1)

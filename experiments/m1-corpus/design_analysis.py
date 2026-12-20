"""Analyse results/design.json (design_modal.py): per dataset, per-subject means per method; across
datasets, means by montage density and paired Wilcoxon tests. Output results/design_summary.json."""
import json, numpy as np, collections
from scipy.stats import wilcoxon
R = {k: v for k, v in json.load(open("results/design.json")).items() if "rows" in v}
dens = lambda c: "<24" if c < 24 else ("24-69" if c < 70 else ">=70")
ds_means = {}                                  # ds -> (exp, method) -> mean over subjects of per-subject mean
for ds, v in R.items():
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for e, m, s, fi, mi, r in v["rows"]:
        if e != "alpha": per[(e, m)][s].append(r)
    ds_means[ds] = {k: float(np.mean([np.mean(x) for x in d.values()])) for k, d in per.items()}
G = ["<24", "24-69", ">=70", "all"]
def group(g): return [d for d in R if g == "all" or dens(R[d]["n_chans"]) == g]
out = {"n_datasets": len(R), "tables": {}, "tests": {}}
def table(exp, methods):
    print(f"\n{exp}: " + "  ".join(methods))
    for g in G:
        dd = [d for d in group(g) if all((exp, m) in ds_means[d] for m in methods)]
        if not dd: continue
        row = {m: float(np.mean([ds_means[d][(exp, m)] for d in dd])) for m in methods}
        out["tables"][f"{exp}|{g}"] = {"n": len(dd), **row}
        print(f"  {g:6s} n={len(dd):2d}  " + "  ".join(f"{m}={row[m]:.3f}" for m in methods))
def test(exp, a, b):
    for g in G:
        dd = [d for d in group(g) if (exp, a) in ds_means[d] and (exp, b) in ds_means[d]]
        if len(dd) < 3: continue
        x = np.array([ds_means[d][(exp, a)] - ds_means[d][(exp, b)] for d in dd])
        p = float(wilcoxon(x).pvalue) if np.any(x != 0) else 1.0
        out["tests"][f"{exp}|{a}-{b}|{g}"] = {"n": len(dd), "mean": float(x.mean()), "wins": int((x > 0).sum()), "p": p}
        print(f"    {a}-{b} {g:6s}: {x.mean():+.4f}  wins {int((x>0).sum())}/{len(dd)}  p={p:.2g}")
table("E1", ["spline", "cross", "within", "adapted"]); test("E1", "within", "cross"); test("E1", "adapted", "cross")
table("E2", ["spline", "ridge_cv", "ridge_loso", "ridge_spline_loso"]); test("E2", "ridge_spline_loso", "ridge_cv"); test("E2", "ridge_spline_loso", "spline")
table("E3", ["lag0", "lag25ms", "lag50ms"]); test("E3", "lag25ms", "lag0"); test("E3", "lag50ms", "lag0")
for h in ["10ms", "100ms", "250ms"]:
    table("E4", [f"persist_{h}", f"ridge_{h}"]); test("E4", f"ridge_{h}", f"persist_{h}")
table("E6", ["spline_Z", "spline_G", "ridge_Z", "ridge_G"]); test("E6", "spline_G", "spline_Z"); test("E6", "ridge_G", "ridge_Z")
al = collections.Counter(); als = collections.Counter()
for v in R.values():
    for e, m, *_ in v["rows"]:
        if e == "alpha": a = json.loads(m); al[a["alpha_ridge_loso"]] += 1; als[a["alpha_ridge_spline_loso"]] += 1
out["alpha_loso"] = {str(k): v for k, v in sorted(al.items())}; out["alpha_spline_loso"] = {str(k): v for k, v in sorted(als.items())}
print("\nLOSO alpha (ridge):", out["alpha_loso"], "\nLOSO alpha (ridge_spline):", out["alpha_spline_loso"])
json.dump(out, open("results/design_summary.json", "w"), indent=1)

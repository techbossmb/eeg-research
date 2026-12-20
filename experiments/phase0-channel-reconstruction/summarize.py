"""Summarise results/pilot_v2.json -> printed tables + results/pilot_v2_summary.json"""
import json, numpy as np
r = json.load(open("results/pilot_v2.json"))
methods = ["nearest", "spline", "ridge_spatial", "ridge_spatiotemporal",
           "anyorder_linear_oneshot", "anyorder_linear_autoregressive",
           "anyorder_mlp_oneshot", "anyorder_mlp_autoregressive"]
out = {"by_k": {}, "by_distance": {}, "forecast": {}}
print(f"{'method':32s}" + "".join(f"  k={k:<5d}" for k in (1, 6, 16)))
for m in methods:
    if m not in r: continue
    a = np.array([[row[0], row[2], row[3]] for row in r[m]])
    vals = [float(a[a[:, 0] == k, 2].mean()) for k in (1, 6, 16)]
    out["by_k"][m] = dict(zip(["1", "6", "16"], [round(v, 3) for v in vals]))
    print(f"{m:32s}" + "".join(f"  {v:7.3f}" for v in vals))
bins = [0, 0.03, 0.05, 0.07, 1]
print("\nby distance to nearest known electrode (m):", bins[1:-1])
for m in ["nearest", "spline", "ridge_spatial", "anyorder_mlp_oneshot"]:
    if m not in r: continue
    a = np.array([[row[2], row[3]] for row in r[m]])
    v = [float(a[(a[:, 0] >= lo) & (a[:, 0] < hi), 1].mean()) if ((a[:, 0] >= lo) & (a[:, 0] < hi)).any() else float("nan")
         for lo, hi in zip(bins[:-1], bins[1:])]
    out["by_distance"][m] = [round(x, 3) for x in v]
    print(f"{m:32s}" + "".join(f"  {x:7.3f}" for x in v))
if "forecast" in r:
    print("\nforecast (mean r over channels): model vs persistence")
    for h in ["8ms", "100ms", "250ms", "500ms"]:
        rows = [x for x in r["forecast"] if x[0] == h]
        mo, pe = np.mean([x[2] for x in rows]), np.mean([x[3] for x in rows])
        out["forecast"][h] = {"ridge": round(float(mo), 3), "persistence": round(float(pe), 3)}
        print(f"  {h:6s} ridge={mo:.3f}  persistence={pe:.3f}")
json.dump(out, open("results/pilot_v2_summary.json", "w"), indent=1)

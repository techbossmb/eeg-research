"""Summarise results/m0.json -> results/m0_summary.json (and print a table).
Comparison uses the masks every method ran on (first 4 per k)."""
import json, numpy as np, collections
R = json.load(open("results/m0.json"))["rows"]
M = ["nearest", "spline", "ridge", "reve", "reve+spline"]
rows = [r for r in R if r[3] < 4]
by_k = {m: {k: round(float(np.mean([r[6] for r in rows if r[0] == m and r[2] == k])), 3) for k in (1, 6, 16)} for m in M}
bins = [(0, .035, "<3.5 cm"), (.035, .05, "3.5-5 cm"), (.05, 1, ">5 cm")]
by_dist = {m: {lab: round(float(np.mean([r[6] for r in rows if r[0] == m and lo <= r[5] < hi] or [np.nan])), 3)
               for lo, hi, lab in bins} for m in M}
n_dist = {lab: sum(1 for r in rows if r[0] == "spline" and lo <= r[5] < hi) for lo, hi, lab in bins}
key = lambda r: (r[1], r[2], r[3], r[4])
v = {m: {key(r): r[6] for r in rows if r[0] == m} for m in M}
wins = {f"{a} > {b}": round(float(np.mean([v[a][q] > v[b][q] for q in v[b]])), 3)
        for a, b in [("reve+spline", "spline"), ("reve+spline", "ridge"), ("reve", "spline")]}
all8 = {m: {k: round(float(np.mean([r[6] for r in R if r[0] == m and r[2] == k])), 3) for k in (1, 6, 16)} for m in M[:3]}
out = {"by_k_first4masks": by_k, "by_distance": by_dist, "n_per_distance_bin": n_dist, "share_better": wins, "baselines_all8masks": all8}
json.dump(out, open("results/m0_summary.json", "w"), indent=1)
print(f"{'method':12s} {'k=1':>6s} {'k=6':>6s} {'k=16':>6s} | " + " ".join(f"{b[2]:>9s}" for b in bins))
for m in M:
    print(f"{m:12s} " + " ".join(f"{by_k[m][k]:6.3f}" for k in (1, 6, 16)) + " | " + " ".join(f"{by_dist[m][b[2]]:9.3f}" for b in bins))
print("channels per distance bin:", n_dist); print("share of (fold,mask,channel) cases better:", wins); print("baselines, all 8 masks:", all8)

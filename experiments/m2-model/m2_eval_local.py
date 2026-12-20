"""Evaluate an M2 checkpoint on any machine (no Modal), from frozen eval sets (m2_eval.py export).

  python3 m2_eval_local.py --ckpt /data/runs/lad_M_f100/ckpt.pt --evalset_dir /data/evalsets --out /data/results/lad_M_f100.json
  (optional: --datasets faced,ds002721  --opts bp  --tag @v4bp)

Writes one JSON with a result per dataset (same fields as the Modal evaluation), saving after each dataset.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_evalcore import evaluate_core, HOLDOUT

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--evalset_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default=",".join(HOLDOUT + ["faced", "sleepedf"])); ap.add_argument("--opts", default="")
    ap.add_argument("--tag", default="@v4"); ap.add_argument("--device", default=None)
    a = ap.parse_args()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    for ds in a.datasets.split(","):
        key = f"{run}/{ds}{a.tag}"
        if key in res and "error" not in res[key]: continue
        if not os.path.exists(f"{a.evalset_dir}/{ds}.npz"): res[key] = {"error": "no eval set file"}; continue
        t = time.time()
        try: res[key] = evaluate_core(a.ckpt, ds, a.opts, run=run, device=a.device, evalset_dir=a.evalset_dir)
        except Exception as e: res[key] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        res[key]["sec"] = round(time.time() - t, 1)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
        s = res[key].get("summary")
        print(key, f"M2+cal {s['m2_calib']:.3f} bar {s['ridge_spline']:.3f}" if s else res[key].get("error"), flush=True)

if __name__ == "__main__":
    main()

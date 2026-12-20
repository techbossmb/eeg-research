"""M2 evaluation on held-out data (8 held-out corpus datasets, FACED, Sleep-EDF), never seen in training.
Per dataset: up to 20 people x 6 ten-second samples, a fixed subset of up to 32 good channels, 2-s windows.
Spatial test: ~20% of channels hidden (2 seeded masks). Forecast test: last 0.25 s of all channels hidden.
Compared on identical windows and masks:
  spline (the physics prior)  | spline + ridge correction (alpha by leave-person-out CV; the M1 bar)
  M2 without calibration      | M2 with a calibration window from another sample of the same session
  forecast: persistence vs ridge AR (per-channel, pooled, leave-person-out) vs M2
v3 (run 2): data low-passed at 45 Hz and z-scored per person after filtering (same as cache v2); calibration
window 4 s from another sample of the same person.
v4: 50/60 Hz notch (Q=30) + Butterworth-8 45 Hz low-pass (v3's Butterworth-4 left 98% hum in ds005262);
exact-duplicate channels dropped (NMT stores A1 and A2 as the same signal, which inflated the ridge bar).
opts (comma list): "lp4" = v3 filter; "car" = common-average re-reference after filtering (reference test);
"bp" = extra 1.5-35 Hz band-pass (NMT-like spectrum test).
Scores: Pearson r per hidden channel over a person's windows, averaged over people; uncertainty calibration =
share of true values inside the model's +/-1 and +/-2 sigma (ideal 68% / 95%).
  python3 m2_eval.py run <run> ; python3 m2_eval.py status
"""
import json, os, sys, time
import modal
from m2_evalcore import CODE_VERSION, HOLDOUT
APP = "eeg-m2-eval"
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy", "scipy", "pandas", "pyarrow", "zarr>=3.1", "mne", "scikit-learn")
         .add_local_file("m2_data.py", "/root/m2_data.py").add_local_file("m2_model.py", "/root/m2_model.py")
         .add_local_file("m2_evalcore.py", "/root/m2_evalcore.py"))
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")

@app.function(gpu="T4", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=16384, scaledown_window=2)
def evaluate(run: str, ds: str, opts: str = ""):
    from m2_evalcore import evaluate_core
    return evaluate_core(f"/vol/m2/{run}/ckpt.pt", ds, opts, run=run, device="cuda")

@app.function(volumes={"/vol": vol}, timeout=30 * 60, cpu=2, memory=8192, scaledown_window=2)
def export_evalset(ds: str):
    """Freeze the evaluation selection for one dataset to /vol/evalsets/<ds>.npz (same rng as evaluate)."""
    import numpy as np
    from m2_evalcore import select_people, write_evalset
    vol.reload(); people, raws, chans = select_people(ds, np.random.default_rng(0))
    os.makedirs("/vol/evalsets", exist_ok=True); write_evalset(f"/vol/evalsets/{ds}.npz", people, raws, chans); vol.commit()
    return {"dataset": ds, "people": len(people), "chans": len(chans), "mb": round(os.path.getsize(f"/vol/evalsets/{ds}.npz") / 1e6, 1)}

if __name__ == "__main__":
    cf, rf = "results/eval_calls.json", "results/eval.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run":
        run = sys.argv[2]; dss = sys.argv[3].split(",") if len(sys.argv) > 3 else HOLDOUT + ["faced", "sleepedf"]
        f = modal.Function.from_name(APP, "evaluate")
        for d in dss:
            key = f"{run}/{d}" + (os.environ.get("EVAL_TAG", ""))
            if key not in calls: calls[key] = f.spawn(run, d, os.environ.get("EVAL_OPTS", "")).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "eval jobs")
    elif sys.argv[1] == "export":                    # freeze eval selections to /vol/evalsets (for off-Modal evaluation)
        f = modal.Function.from_name(APP, "export_evalset")
        for d in HOLDOUT + ["faced", "sleepedf"]:
            if f"export/{d}" not in calls: calls[f"export/{d}"] = f.spawn(d).object_id
        json.dump(calls, open(cf, "w"), indent=1); print("export jobs spawned")
    elif sys.argv[1] == "status":
        res = json.load(open(rf)) if os.path.exists(rf) else {}; t0 = time.time()
        for key, cid in calls.items():
            if key in res or time.time() - t0 > 30: continue
            try: res[key] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[key] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
        json.dump(res, open(rf, "w"))
        for key, v in sorted(res.items()):
            if "summary" in v:
                s = v["summary"]; f_ = v["forecast"]
                print(f"{key:22s} {v['n_chans']:3d}ch {v['n_people']:2d}p k={v['k_hidden']:2d} | spline {s['spline']:.3f} ridge+spl {s['ridge_spline']:.3f} "
                      f"M2 {s['m2_nocalib']:.3f} M2+cal {s['m2_calib']:.3f} | cover {s['cover1']:.2f}/{s['cover2']:.2f} | fcst persist {f_['persistence']:.3f} AR {f_.get('ridge_ar', float('nan')):.3f} M2 {f_['m2_calib']:.3f}")
                if "lp_spline" in s:
                    print(f"{'':22s} <40Hz: spline {s['lp_spline']:.3f} ridge+spl {s['lp_ridge_spline']:.3f} M2+cal {s['lp_m2_calib']:.3f} | fcst persist {f_['lp_persistence']:.3f} M2 {f_['lp_m2_calib']:.3f} | hum share {s['hum_power_share']:.3f}")
            elif "error" in v: print(key, "ERROR", v["error"][:300])
            else: print(key, v)
        print("pending:", [k for k in calls if k not in res])

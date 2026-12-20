"""Training cache v3 from v2 (no re-read of the Zarr store): /vol/m2cache_v2 -> /vol/m2cache_v3.
v2 = 45 Hz Butterworth-4 low-pass + per-session z-score. v3 adds, per 10-s sample: 50/60 Hz notch (Q=30) and a
Butterworth-8 45 Hz low-pass (zero-phase; linear, so applying it to z-scored data is equivalent up to the v2 clip),
re-z-scores per session/channel, clips +/-10, and removes duplicate channels (|r| > 0.999 with an earlier channel
of the same session; e.g. NMT stores A1 = A2).
  modal deploy m2_cache3.py ; python3 m2_cache3.py run ; python3 m2_cache3.py status
"""
import json, os, sys, time
import modal
APP = "eeg-m2-cache3"; CODE_VERSION = "c3-notch"; SRC, OUT = "/vol/m2cache_v2", "/vol/m2cache_v3"
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")

@app.function(volumes={"/vol": vol}, timeout=40 * 60, cpu=4, memory=16384, scaledown_window=2)
def convert(dataset: str):
    import numpy as np
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
    vol.reload(); z = np.load(f"{SRC}/{dataset}.npz"); x, S, pos, pc, nch = z["x"], z["sess"], z["pos"].copy(), z["pc"].copy(), z["nch"].copy()
    sos = np.concatenate([tf2sos(*iirnotch(f, 30, fs=200)) for f in (50, 60)] + [butter(8, 45, fs=200, output="sos")])
    X = np.zeros_like(x); dropped = {}; hum_before, hum_after = [], []
    def hum(a):
        F = np.abs(np.fft.rfft(a, axis=1)) ** 2; f = np.fft.rfftfreq(a.shape[1], 1 / 200)
        b = ((f >= 48) & (f <= 52)) | ((f >= 58) & (f <= 62)); return float(np.median(F[:, b].sum(1) / F[:, 1:].sum(1)))
    for k in np.unique(S):
        m = np.where(S == k)[0]; c = int(nch[k])
        seg = x[m, :, :c].astype(np.float32)                                          # (n, 2000, c)
        hum_before.append(hum(seg[:4].transpose(0, 2, 1).reshape(-1, 2000)))
        f_ = np.stack([sosfiltfilt(sos, s, axis=0) for s in seg])                       # per 10-s sample
        a = f_.transpose(2, 0, 1).reshape(c, -1); R = np.corrcoef(a)
        dup = [j for j in range(c) if any(abs(R[i, j]) > 0.999 for i in range(j))]
        keep = [j for j in range(c) if j not in dup]
        if dup: dropped[int(k)] = dup
        f_ = f_[:, :, keep]; c2 = len(keep)
        mu = f_.mean((0, 1)); sd = f_.std((0, 1)) + 1e-6
        X[np.ix_(m, np.arange(2000), np.arange(c2))] = np.clip((f_ - mu) / sd, -10, 10)
        hum_after.append(hum(f_[:4].transpose(0, 2, 1).reshape(-1, 2000)))
        p_, q_ = pos[k, keep].copy(), pc[k, keep].copy(); pos[k] = 0; pc[k] = 0; pos[k, :c2] = p_; pc[k, :c2] = q_; nch[k] = c2
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{dataset}.npz", x=X.astype(np.float16), sess=S, pos=pos, pc=pc, nch=nch)
    vol.commit()
    return {"code": CODE_VERSION, "dataset": dataset, "n": int(len(X)), "hours": len(X) * 10 / 3600,
            "hum_before": float(np.median(hum_before)), "hum_after": float(np.median(hum_after)),
            "sessions_with_duplicates": len(dropped), "sessions": int(len(np.unique(S))), "dup_example": dict(list(dropped.items())[:3])}

if __name__ == "__main__":
    cf, rf = "results/cache3_calls.json", "results/cache3.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run":
        ds = sorted(json.load(open("results/cache2.json")))
        f = modal.Function.from_name(APP, "convert")
        for d in ds:
            if d not in calls: calls[d] = f.spawn(d).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "status":
        res = json.load(open(rf)) if os.path.exists(rf) else {}; t0 = time.time()
        for d, cid in calls.items():
            if d in res or time.time() - t0 > 30: continue
            try: res[d] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[d] = {"dataset": d, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        json.dump(res, open(rf, "w"), indent=1)
        ok = [v for v in res.values() if "n" in v]; bad = [v for v in res.values() if "error" in v]
        print(f"{len(ok)} done, {len(bad)} errors, {len(calls) - len(res)} pending, {sum(v['hours'] for v in ok):.0f} h")
        for v in bad[:5]: print("  ", v["dataset"], v["error"][:300])

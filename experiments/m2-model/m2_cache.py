"""Build the M2 training cache: per training dataset, up to CAP samples spread over its sessions, 32 good channels per
session (fixed within a session so calibration windows share channels), z-scored per session/channel, clipped +/-10,
float16. One .npz per dataset in /vol/m2cache/. Fast in-memory training reads these instead of the Zarr store."""
import json, os, sys, time
import modal
APP = "eeg-m2-cache"; CODE_VERSION = "c2-lp45"
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "pandas", "pyarrow", "zarr>=3.1", "scipy")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")
CAP, NCH = 1500, 32
OUT = "/vol/m2cache_v2"           # v2: low-pass 45 Hz (removes 50/60 Hz mains hum), stats recomputed after filtering

@app.function(volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=16384, scaledown_window=2)
def build(dataset: str):
    import ast, numpy as np, pandas as pd, zarr
    from scipy.signal import butter, sosfiltfilt
    SOS = butter(4, 45, fs=200, output="sos")
    idx = pd.read_parquet("/vol/index/samples.parquet"); idx = idx[(idx.dataset == dataset) & (~idx.holdout)]
    if idx.empty: return {"dataset": dataset, "error": "no training samples"}
    root = zarr.open_group("/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
    rng = np.random.default_rng(abs(hash(dataset)) % 2**32)
    sel = idx.iloc[np.sort(rng.choice(len(idx), min(CAP, len(idx)), replace=False))]
    X, sess_of, pos, pc, nch, keys = [], [], [], [], [], {}
    for b, grp in sel.groupby("bucket"):
        g = root[str(b)]; st = np.asarray(g["stats"][...], dtype=np.float32)
        sd = st[:, 1, :]; med = np.median(sd, 1, keepdims=True) + 1e-12; bad = (sd < 0.05 * med) | (sd > 20 * med)
        P = np.asarray(g["positions"][...], dtype=np.float64)
        A = np.c_[2 * P, np.ones(len(P))]; c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]
        data = np.asarray(g["data"].oindex[grp["sample"].tolist()], dtype=np.float32)
        for x, s in zip(data, grp.session.tolist()):
            if (b, s) not in keys:
                good = np.where(~bad[s])[0]
                if len(good) < 4: keys[(b, s)] = None; continue
                ch = np.sort(rng.choice(good, min(NCH, len(good)), replace=False))
                keys[(b, s)] = len(pos); pp = np.zeros((NCH, 3), np.float32); qq = np.zeros((NCH, 3), np.float32)
                pp[:len(ch)] = P[ch]; qq[:len(ch)] = P[ch] - c; pos.append(pp); pc.append(qq); nch.append(len(ch))
                keys[("ch", b, s)] = ch
            k = keys[(b, s)]
            if k is None: continue
            ch = keys[("ch", b, s)]
            xf = sosfiltfilt(SOS, x[:, ch].astype(np.float64), axis=0).astype(np.float32)   # (2000, c) µV, < 45 Hz
            zz = np.zeros((2000, NCH), np.float32); zz[:, :len(ch)] = xf
            X.append(zz); sess_of.append(k)
    if not X: return {"dataset": dataset, "error": "no usable sessions"}
    X = np.stack(X); S = np.array(sess_of, np.int32)
    for k in np.unique(S):                       # per-session, per-channel z-score of the filtered signal
        m = S == k; c = int(nch[k]); seg = X[m][:, :, :c]
        mu = seg.mean((0, 1)); sd = seg.std((0, 1)) + 1e-6
        X[np.ix_(m, np.arange(2000), np.arange(c))] = np.clip((seg - mu) / sd, -10, 10)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{dataset}.npz", x=X.astype(np.float16), sess=S, pos=np.stack(pos), pc=np.stack(pc), nch=np.array(nch, np.int16))
    vol.commit()
    return {"code": CODE_VERSION, "dataset": dataset, "n": len(X), "sessions": len(pos), "hours": len(X) * 10 / 3600}

if __name__ == "__main__":
    cf, rf = "results/cache2_calls.json", "results/cache2.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run":
        summ = json.load(open("../m1-corpus/results/corpus_index_summary.json"))["datasets"]
        ds = sorted(d for d, v in summ.items() if not v["holdout"])
        f = modal.Function.from_name(APP, "build")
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
        json.dump(res, open(rf, "w"))
        ok = [v for v in res.values() if "n" in v]; bad = [v for v in res.values() if "error" in v]
        print(f"{len(ok)} done, {len(bad)} errors, {len(calls) - len(res)} pending, {sum(v['hours'] for v in ok):.0f} h cached")
        for v in bad[:5]: print("  ", v["dataset"], v["error"][:200])

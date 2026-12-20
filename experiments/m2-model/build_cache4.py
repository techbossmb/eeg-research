"""Training cache v4, built on the GPU machine straight from EEGDash's public S3 bucket (eegdash-corpus-reve-v0, the
deduplicated successor of eegdash-corpus-v0, which was removed from Hugging Face on 2026-12-15): ~10x the v3 cache.

  python3 build_cache4.py <work_dir> <out_name> <cap_h> <peers_cap_h> <procs>

Phase 1 (download): for every TRAINING dataset (holdouts excluded) choose shard files spread evenly over its buckets
  up to cap_h hours (PEERS ds004395: peers_cap_h) and download them + bucket metadata over HTTPS (public, no account)
  to <work>/data/eegdash-reve-v0, checking each file's size and SHA-256 against the published file list. Resumable.
Phase 2 (build): per dataset, same cleaning as cache v3 (v2 Butterworth-4 45 Hz, then 50/60 Hz notch Q=30 +
  Butterworth-8 45 Hz, zero-phase), 32 good channels per session (fixed within a session; bad = flat / huge by the
  corpus stats, the M1 rule), duplicate channels (|r| > 0.999) removed, z-scored per session/channel, clipped +/-10,
  float16 -> <work>/data/<out_name>/<dataset>.npz with the v3 keys (x, sess, pos, pc, nch).
Writes progress to $RESULT_DIR/out.json."""
import json, math, os, sys, time, glob, subprocess
work, out_name, cap_h, peers_cap_h, procs = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
try:
    import zarr  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zarr>=3.1"], check=True)
import numpy as np, pandas as pd, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://eegdash-public.s3.us-east-2.amazonaws.com/corpora/eegdash-corpus-reve-v0"
STORE, SHARD, NCH, PEERS = "eegdash-corpus-reve-v0.zarr", 128, 32, "ds004395"
HOLDOUT = ["ds004706", "nm000181", "ds002721", "ds005262", "nm000244", "ds005505", "ds003004", "nm000250"]
LOCAL = f"{work}/data/eegdash-reve-v0"; OUT = f"{work}/data/{out_name}"; os.makedirs(OUT, exist_ok=True)
rd = os.environ.get("RESULT_DIR", f"{work}/results/build_cache4"); os.makedirs(rd, exist_ok=True)
status = {"phase": "plan", "source": BASE, "cap_h": cap_h, "peers_cap_h": peers_cap_h, "datasets": {}}
def save(): json.dump(status, open(f"{rd}/out.json", "w"), indent=1)

def plan():
    files = pd.read_csv(f"{BASE}/{STORE[:-5]}-files.csv"); b = pd.read_csv(f"{BASE}/{STORE[:-5]}-buckets.csv")
    b = b[~b.dataset.isin(HOLDOUT)].copy(); b["n_shards"] = (b.n_samples / SHARD).apply(math.ceil)
    byp = files.set_index("path")
    sel, want = {}, {}
    for ds, g in b.groupby("dataset"):
        cap = peers_cap_h if ds == PEERS else cap_h
        total = int(g.n_shards.sum()); take = min(max(1, round(cap * 3600 / 10 / SHARD)), total); s = {}
        for _, row in g.iterrows():
            k = max(1, round(take * row.n_shards / total)); n = int(row.n_shards); bk = int(row.bucket)
            s[bk] = sorted(set(int(round(i * (n - 1) / max(1, k - 1))) for i in range(k))) if k > 1 else [n // 2]
        sel[ds] = s
        paths = [f"{STORE}/zarr.json"]
        for bk, idx in s.items():
            pre = f"{STORE}/{bk}/"
            paths += [p for p in files.path[files.path.str.startswith(pre)] if "/data/c/" not in p]
            paths += [f"{pre}data/c/{i}/0/0" for i in idx]
        want[ds] = [(p, int(byp.loc[p, "size"]), byp.loc[p, "sha256"]) for p in paths if p in byp.index]
    return sel, want

def _get(entry):
    path, size, sha = entry; target = f"{LOCAL}/{path}"
    if os.path.exists(target) and os.path.getsize(target) == size: return 0
    os.makedirs(os.path.dirname(target), exist_ok=True)
    for attempt in range(5):
        try:
            h = hashlib.sha256(); tmp = target + ".part"
            with urllib.request.urlopen(f"{BASE}/{path}", timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk: break
                    h.update(chunk); f.write(chunk)
            if os.path.getsize(tmp) != size or h.hexdigest() != sha: raise IOError(f"size/sha mismatch for {path}")
            os.replace(tmp, target); return size
        except Exception:
            if attempt == 4: raise
            time.sleep(10 * (attempt + 1))

def download(ds, entries):
    with ThreadPoolExecutor(16) as pool: return sum(pool.map(_get, entries))

def build(args):
    """One dataset -> one .npz (runs in a worker process)."""
    ds, s = args
    import ast, zarr, numpy as np
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
    if os.path.exists(f"{OUT}/{ds}.npz"): return {"dataset": ds, "skipped": "exists"}
    SOS = np.concatenate([butter(4, 45, fs=200, output="sos")] + [tf2sos(*iirnotch(f, 30, fs=200)) for f in (50, 60)]
                         + [butter(8, 45, fs=200, output="sos")])
    root = zarr.open_group(f"{LOCAL}/{STORE}", mode="r")
    import zlib; rng = np.random.default_rng(zlib.crc32(ds.encode()))
    segs = {}                                                        # (bucket, session) -> list of (2000, c) filtered µV
    meta = {}
    for bk, idx in s.items():
        g = root[str(bk)]; st = np.asarray(g["stats"][...], dtype=np.float32); sd = st[:, 1, :]
        med = np.median(sd, 1, keepdims=True) + 1e-12; bad = (sd < 0.05 * med) | (sd > 20 * med)
        P = np.asarray(g["positions"][...], dtype=np.float64)
        A = np.c_[2 * P, np.ones(len(P))]; cen = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]
        ses = np.asarray(g["session"][...]); n = g["data"].shape[0]
        for i in idx:
            a, e = i * SHARD, min((i + 1) * SHARD, n)
            data = np.asarray(g["data"][a:e], dtype=np.float32)            # (m, 2000, C)
            for x, sid in zip(data, ses[a:e].tolist()):
                key = (bk, int(sid))
                if key not in meta:
                    good = np.where(~bad[sid])[0]
                    meta[key] = None if len(good) < 4 else (np.sort(rng.choice(good, min(NCH, len(good)), replace=False)), P, cen)
                if meta[key] is None: continue
                ch = meta[key][0]
                segs.setdefault(key, []).append(sosfiltfilt(SOS, x[:, ch].astype(np.float64), axis=0).astype(np.float32))
    X, S, pos, pc, nch, dups = [], [], [], [], [], 0
    for key, lst in segs.items():
        ch, P, cen = meta[key]; f_ = np.stack(lst); c = f_.shape[2]
        a = f_.transpose(2, 0, 1).reshape(c, -1); R = np.corrcoef(a)
        keep = [j for j in range(c) if not any(abs(R[i, j]) > 0.999 for i in range(j))]
        dups += c - len(keep)
        if len(keep) < 4: continue
        f_ = f_[:, :, keep]; c2 = len(keep)
        mu = f_.mean((0, 1)); sd = f_.std((0, 1)) + 1e-6
        k = len(pos); pp = np.zeros((NCH, 3), np.float32); qq = np.zeros((NCH, 3), np.float32)
        pp[:c2] = P[ch][keep]; qq[:c2] = P[ch][keep] - cen; pos.append(pp); pc.append(qq); nch.append(c2)
        z = np.zeros((len(f_), 2000, NCH), np.float16); z[:, :, :c2] = np.clip((f_ - mu) / sd, -10, 10)
        X.append(z); S += [k] * len(f_)
    if not X: return {"dataset": ds, "error": "no usable sessions"}
    X = np.concatenate(X)
    np.savez(f"{OUT}/{ds}.tmp.npz", x=X, sess=np.array(S, np.int32), pos=np.stack(pos), pc=np.stack(pc), nch=np.array(nch, np.int16))
    os.replace(f"{OUT}/{ds}.tmp.npz", f"{OUT}/{ds}.npz")
    return {"dataset": ds, "n": int(len(X)), "hours": round(len(X) * 10 / 3600, 1), "sessions": len(pos), "dup_channels": int(dups)}

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    sel, want = plan(); status["planned_h"] = {d: round(sum(len(v) for v in s.values()) * SHARD * 10 / 3600, 1) for d, s in sel.items()}
    status["planned_download_gb"] = round(sum(e[1] for w in want.values() for e in w) / 1e9, 1)
    status["phase"] = "download+build"; save()
    t0 = time.time()
    with ProcessPoolExecutor(procs) as ex:
        futs = {}
        for ds in sorted(sel, key=lambda d: status["planned_h"][d]):        # small datasets first
            t = time.time(); gb = download(ds, want[ds]) / 1e9
            status["datasets"][ds] = {"downloaded_gb": round(gb, 2), "download_min": round((time.time() - t) / 60, 1)}; save()
            futs[ex.submit(build, (ds, sel[ds]))] = ds
            for f in [f for f in futs if f.done()]:
                status["datasets"][futs.pop(f)].update(f.result() if not f.exception() else {"error": repr(f.exception())[:300]}); save()
        for f in as_completed(list(futs)):
            status["datasets"][futs[f]].update(f.result() if not f.exception() else {"error": repr(f.exception())[:300]}); save()
    ok = [v for v in status["datasets"].values() if "n" in v]
    status.update(phase="done", minutes=round((time.time() - t0) / 60, 1), n_datasets=len(ok),
                  hours=round(sum(v["hours"] for v in ok), 1), errors=[d for d, v in status["datasets"].items() if "error" in v],
                  gb=round(sum(os.path.getsize(p) for p in glob.glob(f"{OUT}/*.npz")) / 1e9, 1))
    save(); print(json.dumps({k: v for k, v in status.items() if k != "datasets"}))

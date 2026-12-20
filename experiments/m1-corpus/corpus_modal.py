"""M1: pull a diverse slice of the EEGDash Corpus (HF: EEGDash/eegdash-corpus-v0) into a Modal Volume.
Runs entirely on Modal (CPU containers download from Hugging Face directly). The HF token lives in the
Modal Secret "huggingface", created by Babatunde; Claude never sees it.

  modal deploy corpus_modal.py
  python3 corpus_modal.py inspect      # repo file listing + small metadata tables -> results/corpus_inventory.json
"""
import json, os, sys
import modal

APP, REPO = "eeg-m1-corpus", "EEGDash/eegdash-corpus-v0"
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub>=0.34", "pandas", "pyarrow", "zarr>=3.1", "numpy")
app = modal.App(APP, image=image)
hf = modal.Secret.from_name("huggingface")
vol = modal.Volume.from_name("eeg-corpus", create_if_missing=True)
CAP_H = 5.0                       # hours per dataset in slice v0 (~370 h, ~60 GB); storage billing to be confirmed before growing
SHARD = 128                       # samples (10 s each) per Zarr shard file

@app.function(secrets=[hf], timeout=20 * 60, cpu=2)
def inspect():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = api.list_repo_tree(REPO, repo_type="dataset", recursive=True)
    listing = [{"path": f.path, "size": getattr(f, "size", None)} for f in files]
    small = {}
    for f in listing:
        p = f["path"]
        if (f["size"] or 0) < 5_000_000 and p.lower().endswith((".csv", ".tsv", ".json", ".md", ".parquet", ".txt", ".bib")) and p.count("/") <= 1:
            local = hf_hub_download(REPO, p, repo_type="dataset")
            if p.endswith(".parquet"):
                import pandas as pd
                small[p] = pd.read_parquet(local).head(2000).to_csv(index=False)
            else:
                small[p] = open(local, errors="replace").read()[:400_000]
    tot = sum(f["size"] or 0 for f in listing)
    return {"n_files": len(listing), "total_bytes": tot, "top_level": sorted({f["path"].split("/")[0] for f in listing}),
            "listing_head": listing[:300], "small_files": small}

@app.function(secrets=[hf], timeout=30 * 60, cpu=4)
def bucket_meta(buckets: list):
    """Everything in a bucket except the signal shards: positions, channel names, session index, stats."""
    import zarr, numpy as np
    from huggingface_hub import snapshot_download
    pats = []
    for b in buckets:
        pats += [f"eegdash-corpus-v0.zarr/zarr.json", f"eegdash-corpus-v0.zarr/{b}/zarr.json", f"eegdash-corpus-v0.zarr/{b}/*/zarr.json",
                 f"eegdash-corpus-v0.zarr/{b}/*/c/*"]
    # exclude the big signal array's chunks
    local = snapshot_download(REPO, repo_type="dataset", allow_patterns=pats,
                              ignore_patterns=[f"eegdash-corpus-v0.zarr/{b}/data/c/*" for b in buckets] + [f"eegdash-corpus-v0.zarr/{b}/data/c/*/*" for b in buckets])
    root = zarr.open_group(f"{local}/eegdash-corpus-v0.zarr", mode="r")
    out = {}
    for b in buckets:
        g = root[str(b)]
        info = {"attrs": dict(g.attrs), "arrays": {}}
        for name, arr in g.arrays():
            info["arrays"][name] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "attrs": dict(arr.attrs)}
            if name != "data" and arr.size < 200_000:
                info["arrays"][name]["values"] = np.asarray(arr[...]).tolist()
        out[str(b)] = info
    return out

@app.function(secrets=[hf], volumes={"/vol": vol}, timeout=60 * 60, cpu=2)
def pull_dataset(dataset: str, cap_h: float = CAP_H):
    """Copy one dataset's slice into the Volume: all bucket metadata + shard files spread evenly
    across its buckets (so many sessions/subjects are covered), up to cap_h hours."""
    import math, io, pandas as pd
    from huggingface_hub import hf_hub_download, snapshot_download
    b = pd.read_csv(hf_hub_download(REPO, "eegdash-corpus-v0-buckets.csv", repo_type="dataset"))
    b = b[b.dataset == dataset].copy()
    b["n_shards"] = (b.n_samples / SHARD).apply(math.ceil)
    want = max(1, round(cap_h * 3600 / 10 / SHARD))
    total = int(b.n_shards.sum()); take = min(want, total)
    pats, sel = ["eegdash-corpus-v0.zarr/zarr.json"], {}
    for _, row in b.iterrows():
        k = max(1, round(take * row.n_shards / total))
        idx = sorted(set(int(round(x)) for x in [i * (row.n_shards - 1) / max(1, k - 1) for i in range(k)])) if k > 1 else [row.n_shards // 2]
        bk = int(row.bucket); sel[bk] = idx
        pats += [f"eegdash-corpus-v0.zarr/{bk}/zarr.json", f"eegdash-corpus-v0.zarr/{bk}/*/zarr.json"]
        pats += [f"eegdash-corpus-v0.zarr/{bk}/{a}/c/*" for a in ("positions", "session", "stats")]
        pats += [f"eegdash-corpus-v0.zarr/{bk}/data/c/{i}/*" for i in idx]
    snapshot_download(REPO, repo_type="dataset", local_dir="/vol/eegdash-corpus-v0", allow_patterns=pats, max_workers=16)
    os.makedirs("/vol/selection", exist_ok=True)
    rec = {"dataset": dataset, "cap_h": cap_h, "shards": {str(k): v for k, v in sel.items()},
           "hours_selected": sum(len(v) for v in sel.values()) * SHARD * 10 / 3600, "hours_total": float(b.n_samples.sum() * 10 / 3600)}
    json.dump(rec, open(f"/vol/selection/{dataset}.json", "w"))
    vol.commit()
    return rec

@app.function(volumes={"/vol": vol}, timeout=15 * 60, cpu=2)
def verify(dataset: str):
    import zarr, numpy as np
    sel = json.load(open(f"/vol/selection/{dataset}.json"))
    root = zarr.open_group("/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
    out = {}
    for bk, idx in sel["shards"].items():
        g = root[bk]; d = g["data"]; i = idx[0]
        x = np.asarray(d[i * SHARD:(i + 1) * SHARD])
        st = np.asarray(g["stats"][...]); ses = np.asarray(g["session"][i * SHARD:(i + 1) * SHARD])
        out[bk] = {"shape": list(d.shape), "read_shape": list(x.shape), "all_zero": bool((x == 0).all()), "nan": int(np.isnan(x).sum()),
                   "std_uv_median": float(np.median(x.std(1))), "sessions_in_shard": sorted(set(ses.tolist()))[:5],
                   "n_channels": len(g.attrs["channels"])}
    return out

# Whole datasets kept out of training, for M4's "new dataset / new device" test (plus FACED and Sleep-EDF outside the corpus).
HOLDOUT = ["ds004706", "nm000181", "ds002721", "ds005262", "nm000244", "ds005505", "ds003004", "nm000250"]

@app.function(volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=8192)
def build_index():
    """Quality flags + training index for everything pulled so far.
    Per session x channel (from the stored per-session stats): flat if std < 5% of the session's median
    channel std, broken if > 20x (same rule as the Phase 0 pilot). Per dataset: median channel std in uV
    (sane range 2-500 uV; outside -> unit_flag). Per bucket: positions inside ZUNA/REVE's +/-0.12 m box.
    Writes /vol/index/samples.parquet (one row per selected 10-s sample) and /vol/index/summary.json."""
    import glob, zarr, numpy as np, pandas as pd
    root = zarr.open_group("/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
    rows, summ = [], {}
    for f in sorted(glob.glob("/vol/selection/*.json")):
        sel = json.load(open(f)); ds = sel["dataset"]; dsd = {"buckets": {}, "hours": sel["hours_selected"], "holdout": ds in HOLDOUT}
        stds = []
        for bk, idx in sel["shards"].items():
            g = root[bk]; st = np.asarray(g["stats"][...]); sd = st[:, 1, :]          # (sessions, chans)
            med = np.median(sd, 1, keepdims=True) + 1e-12
            bad = (sd < 0.05 * med) | (sd > 20 * med)                                  # (sessions, chans)
            stds.append(np.median(sd))
            pos = np.asarray(g["positions"][...]); n = g["data"].shape[0]
            ses = np.asarray(g["session"][...])
            for i in idx:
                a, b = i * SHARD, min((i + 1) * SHARD, n)
                for k in range(a, b):
                    rows.append((ds, int(bk), k, int(ses[k]), int(bad[ses[k]].sum()), ds in HOLDOUT))
            dsd["buckets"][bk] = {"n_chans": len(g.attrs["channels"]), "bad_frac": float(bad.mean()),
                                  "pos_in_box": bool((np.abs(pos) <= 0.12).all()), "pos_abs_max": float(np.abs(pos).max())}
        dsd["median_std_uv"] = float(np.median(stds)); dsd["unit_flag"] = not (2 <= dsd["median_std_uv"] <= 500)
        summ[ds] = dsd
    df = pd.DataFrame(rows, columns=["dataset", "bucket", "sample", "session", "n_bad_chans", "holdout"])
    os.makedirs("/vol/index", exist_ok=True); df.to_parquet("/vol/index/samples.parquet")
    json.dump(summ, open("/vol/index/summary.json", "w"), indent=1); vol.commit()
    return {"n_samples": len(df), "hours": len(df) * 10 / 3600, "train_hours": float((~df.holdout).sum() * 10 / 3600),
            "holdout_hours": float(df.holdout.sum() * 10 / 3600), "datasets": summ}

if __name__ == "__main__":
    if sys.argv[1] == "inspect":
        os.makedirs("results", exist_ok=True)
        r = modal.Function.from_name(APP, "inspect").remote()
        json.dump(r, open("results/corpus_inventory.json", "w"), indent=1)
        print(r["n_files"], "files,", round(r["total_bytes"] / 1e12, 2), "TB; top level:", r["top_level"][:20])
        print("small files:", {k: len(v) for k, v in r["small_files"].items()})
    elif sys.argv[1] == "pull":
        import io, pandas as pd
        r = json.load(open("results/corpus_inventory.json"))
        ds = sorted(pd.read_csv(io.StringIO(r["small_files"]["eegdash-corpus-v0-buckets.csv"])).dataset.unique())
        if len(sys.argv) > 2: ds = sys.argv[2].split(",")
        cap = float(os.environ.get("CAP_H", CAP_H)); tag = os.environ.get("PULL_TAG", "")
        cf = f"results/pull_calls{tag}.json"
        f = modal.Function.from_name(APP, "pull_dataset")
        calls = json.load(open(cf)) if os.path.exists(cf) else {}
        for d in ds:
            if d not in calls: calls[d] = f.spawn(d, cap).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "pull jobs at cap", cap)
    elif sys.argv[1] == "pull_status":
        tag = os.environ.get("PULL_TAG", ""); cf, rf = f"results/pull_calls{tag}.json", f"results/pull_results{tag}.json"
        calls = json.load(open(cf)); res = json.load(open(rf)) if os.path.exists(rf) else {}
        for d, cid in calls.items():
            if d in res and "error" not in res[d]: continue
            try: res[d] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[d] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        json.dump(res, open(rf, "w"), indent=1)
        ok = {d: v for d, v in res.items() if "error" not in v}; bad = {d: v for d, v in res.items() if "error" in v}
        print(f"{len(ok)}/{len(calls)} done, {len(bad)} errors, {sum(v['hours_selected'] for v in ok.values()):.0f} h pulled")
        for d, v in list(bad.items())[:5]: print("ERR", d, v["error"][:200])
    elif sys.argv[1] == "verify":
        print(json.dumps(modal.Function.from_name(APP, "verify").remote(sys.argv[2]), indent=1)[:1500])
    elif sys.argv[1] == "index":
        c = modal.Function.from_name(APP, "build_index").spawn(); open("results/index_call.txt", "w").write(c.object_id); print(c.object_id)
    elif sys.argv[1] == "index_status":
        try:
            r = modal.FunctionCall.from_id(open("results/index_call.txt").read()).get(timeout=0)
            json.dump(r, open("results/corpus_index_summary.json", "w"), indent=1)
            print({k: v for k, v in r.items() if k != "datasets"})
            d = r["datasets"]; print("unit-flagged:", sorted(k for k, v in d.items() if v["unit_flag"]))
            print("positions outside box:", sorted(k for k, v in d.items() if not all(b["pos_in_box"] for b in v["buckets"].values())))
        except TimeoutError: print("running")
    elif sys.argv[1] == "meta":
        bs = [int(x) for x in sys.argv[2].split(",")]
        c = modal.Function.from_name(APP, "bucket_meta").spawn(bs); print(c.object_id)
        open("results/meta_call.txt", "w").write(c.object_id)

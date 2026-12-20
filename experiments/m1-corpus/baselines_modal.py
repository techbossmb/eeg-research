"""M1 step 3: per-dataset baselines for channel reconstruction on corpus slice v0 (Modal Volume eeg-corpus).

For each dataset (largest montage bucket only), with data z-scored per session and channel using the
corpus's stored stats (so the unit errors found in M1 don't matter) and bad channel-sessions excluded:
  hidden channels: 1, ~20% and ~50% of the montage; 4 random masks each (seeded)
  nearest   copy the nearest visible electrode
  spline    spherical spline (Perrin 1989; MNE), positions centred by a least-squares sphere fit
  ridge     per-mask ridge from visible channels, trained on other subjects (5-fold by subject), alpha=1
  ridge_cv  same, alpha chosen by efficient leave-one-out CV over 1e-1..1e5
  ridge_spline  ridge shrunk toward the spline weights (spline + CV-ridge on the spline's residual)
Per-subject scores (subj_rows) are kept for paired significance tests.
Metric: Pearson r per hidden channel over a test subject's samples, averaged over subjects.
One Modal call per dataset (CPU). Up to 40 samples (400 s) per subject, 8 s-per-sample time points subsampled.

  modal deploy baselines_modal.py ; python3 baselines_modal.py run ; python3 baselines_modal.py status
"""
import json, os, re, sys
import modal

APP = "eeg-m1-baselines"
CODE_VERSION = "v4-ridgecv-splineprior"
image = modal.Image.debian_slim(python_version="3.11").pip_install("zarr>=3.1", "numpy", "scipy", "scikit-learn", "mne", "pandas", "pyarrow")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")
ROOT = "/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr"

@app.function(volumes={"/vol": vol}, timeout=40 * 60, cpu=4, memory=16384, scaledown_window=2)
def run_dataset(dataset: str):
    import zarr, numpy as np, pandas as pd, ast
    from sklearn.linear_model import Ridge, RidgeCV
    from mne.channels.interpolation import _make_interpolation_matrix
    idx = pd.read_parquet("/vol/index/samples.parquet"); idx = idx[idx.dataset == dataset]
    if idx.empty: return {"dataset": dataset, "error": "no samples"}
    root = zarr.open_group(ROOT, mode="r")
    lst = lambda v: v if isinstance(v, list) else ast.literal_eval(v)
    # pool every bucket that shares the most common electrode set in this dataset
    groups = {}
    for b0, n in idx.groupby("bucket").size().items():
        groups.setdefault(tuple(lst(root[str(b0)].attrs["channels"])), []).append((int(b0), int(n)))
    chan_key, members = max(groups.items(), key=lambda kv: sum(n for _, n in kv[1]))
    bks = [b0 for b0, _ in members]; bk = bks[0]
    chans = list(chan_key); C = len(chans)
    P = np.asarray(root[str(bk)]["positions"][...], dtype=float)
    A = np.c_[2 * P, np.ones(len(P))]; f = (P ** 2).sum(1); c = np.linalg.lstsq(A, f, rcond=None)[0][:3]; Pc = P - c
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    recs = []                       # (bucket, session, subject, stats row, bad row)
    for b0 in bks:
        g = root[str(b0)]; sess = lst(g.attrs["sessions"]); st = np.asarray(g["stats"][...], dtype=float)
        sd = st[:, 1, :]; med = np.median(sd, 1, keepdims=True) + 1e-12; bad = (sd < 0.05 * med) | (sd > 20 * med)
        smp = sorted(idx[idx.bucket == b0]["sample"].tolist()); ses = np.asarray(g["session"].oindex[smp])
        for k0, s0 in zip(smp, ses):
            m = re.search(r"sub-([A-Za-z0-9]+)", sess[s0]["file"])
            recs.append((b0, k0, s0, m.group(1) if m else f"{b0}_{s0}", st[s0], bad[s0]))
    badm = np.array([r[5] for r in recs]); keepc = np.where(badm.mean(0) <= 0.10)[0]
    n_dropped_ch = C - len(keepc)
    chans = [chans[j] for j in keepc]; Pc = Pc[keepc]; D = D[np.ix_(keepc, keepc)]; C = len(keepc)
    X = {}; ses_seen, ses_drop = set(), set()
    by_b = {}
    for r in recs: by_b.setdefault(r[0], []).append(r)
    for b0, rr in by_b.items():
        data = np.asarray(root[str(b0)]["data"].oindex[[r[1] for r in rr]], dtype=np.float32)[:, :, keepc]
        for x, (b_, k0, s0, sub, strow, badrow) in zip(data, rr):
            ses_seen.add((b_, s0))
            if badrow[keepc].any(): ses_drop.add((b_, s0)); continue
            if len(X.setdefault(sub, [])) >= 40: continue
            z = (x - strow[0][keepc]) / (strow[1][keepc] + 1e-12)
            X[sub].append(z[::25])
    subs = sorted(k for k, v in X.items() if len(v) >= 3)
    diag = {"buckets_pooled": len(bks), "sessions_used": len(ses_seen), "sessions_dropped": len(ses_drop), "channels_dropped": int(n_dropped_ch),
            "subjects_seen": len({r[3] for r in recs})}
    if len(subs) < 5: return {"code": CODE_VERSION, "dataset": dataset, "error": f"only {len(subs)} usable subjects", "n_chans": C, **diag}
    X = {k: np.concatenate(X[k]) for k in subs}                            # (T, C) per subject
    folds = [subs[i::5] for i in range(5)]
    ks = sorted(set([1, max(1, round(0.2 * C)), max(1, round(0.5 * C))]))
    masks = {k: [sorted(np.random.default_rng(1000 * k + m).choice(C, k, replace=False).tolist()) for m in range(4)] for k in ks}
    rows, subj_rows, alpha_log = [], [], []
    def r_(y, yh):
        y = y - y.mean(0); yh = yh - yh.mean(0)
        return (y * yh).sum(0) / np.sqrt((y ** 2).sum(0) * (yh ** 2).sum(0) + 1e-12)
    for fi, te in enumerate(folds):
        tr = [s for s in subs if s not in te]
        Xtr = np.concatenate([X[s] for s in tr])
        for k, ms in masks.items():
            for mi, miss in enumerate(ms):
                obs = [j for j in range(C) if j not in miss]
                W = _make_interpolation_matrix(Pc[obs], Pc[miss])
                Xo, Ym = Xtr[:, obs], Xtr[:, miss]
                rg = Ridge(alpha=1.0).fit(Xo, Ym)
                alphas = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
                rcv = RidgeCV(alphas=alphas).fit(Xo, Ym)
                # ridge shrunk toward the spline weights: W = W_spline + ridge fit of the spline's residual
                rsp = RidgeCV(alphas=alphas).fit(Xo, Ym - Xo @ W.T)
                nn = [obs[int(np.argmin(D[m, obs]))] for m in miss]
                res = {"nearest": [], "spline": [], "ridge": [], "ridge_cv": [], "ridge_spline": []}
                for s in te:
                    y, xo = X[s][:, miss], X[s][:, obs]
                    sp = xo @ W.T
                    preds = {"nearest": X[s][:, nn], "spline": sp, "ridge": rg.predict(xo).reshape(len(y), -1),
                             "ridge_cv": rcv.predict(xo).reshape(len(y), -1), "ridge_spline": sp + rsp.predict(xo).reshape(len(y), -1)}
                    for meth, p in preds.items():
                        rr = r_(y, p); res[meth].append(rr)
                        subj_rows.append([meth, fi, k, mi, s, float(np.mean(rr))])
                alpha_log.append([fi, k, mi, float(rcv.alpha_), float(rsp.alpha_)])
                for meth, v in res.items():
                    v = np.mean(v, 0)
                    for j, ch in enumerate(miss):
                        rows.append([meth, fi, k, mi, chans[ch], float(D[ch, obs].min()), float(v[j])])
    summ = {}
    for meth in ("nearest", "spline", "ridge", "ridge_cv", "ridge_spline"):
        summ[meth] = {str(k): float(np.mean([r[6] for r in rows if r[0] == meth and r[2] == k])) for k in ks}
    return {"code": CODE_VERSION, "dataset": dataset, "bucket": bk, "n_chans": C, "n_subjects": len(subs), "ks": ks, "summary": summ, "rows": rows, "subj_rows": subj_rows, "alphas": alpha_log, **diag}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cf, rf = "results/baseline_calls.json", "results/baselines.json"
    if sys.argv[1] == "run":
        import pandas as pd
        r = json.load(open("results/corpus_index_summary.json")); ds = sorted(r["datasets"])
        if len(sys.argv) > 2: ds = sys.argv[2].split(",")
        f = modal.Function.from_name(APP, "run_dataset")
        calls = json.load(open(cf)) if os.path.exists(cf) else {}
        for d in ds:
            if d not in calls: calls[d] = f.spawn(d).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "status":
        calls = json.load(open(cf)); res = json.load(open(rf)) if os.path.exists(rf) else {}
        import time; t0 = time.time()
        for d, cid in calls.items():
            if d in res: continue
            if time.time() - t0 > 30: break
            try: res[d] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[d] = {"dataset": d, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        json.dump(res, open(rf, "w"))
        ok = [v for v in res.values() if "summary" in v]; bad = [v for v in res.values() if "error" in v]
        print(f"{len(ok)} done, {len(bad)} skipped/errors, {len(calls) - len(res)} running")
        for v in bad[:8]: print("  -", v["dataset"], v["error"][:150], {k: v.get(k) for k in ("sessions_used", "sessions_dropped", "channels_dropped", "subjects_seen")})
        for v in ok[:3]: print("  +", v["dataset"], v["n_chans"], "ch,", v["n_subjects"], "subj", {m: {k: round(x, 3) for k, x in d.items()} for m, d in v["summary"].items()})

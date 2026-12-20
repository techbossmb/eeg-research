"""M1 check: does adaptation carry over to a different recording session?
Datasets where >= 5 people have >= 2 sessions in the slice. Per test person: test = later 75% of session B;
calibration = first 25% of B (same session) or the same number of samples from session A (other session).
Methods (ridge_cv, ~20% of channels hidden, 2 masks, 5 folds by person, per-channel z-score per session):
  cross (other people) | within_same / adapted_same (calibrate on B) | within_other / adapted_other (calibrate on A) | spline
  modal deploy crosssession_modal.py ; python3 crosssession_modal.py run ; python3 crosssession_modal.py status
"""
import json, os, re, sys, time
import modal
APP = "eeg-m1-crosssession"; CODE_VERSION = "x1"
image = modal.Image.debian_slim(python_version="3.11").pip_install("zarr>=3.1", "numpy", "scipy", "scikit-learn", "mne", "pandas", "pyarrow")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")
ROOT = "/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr"

@app.function(volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=16384, scaledown_window=2)
def run_dataset(dataset: str):
    import zarr, numpy as np, pandas as pd, ast
    from sklearn.linear_model import RidgeCV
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
            recs.append((b0, k0, s0, m.group(1) if m else f"{b0}_{s0}", st[s0], bad[s0], sess[s0]["file"]))
    badm = np.array([r[5] for r in recs]); keepc = np.where(badm.mean(0) <= 0.10)[0]
    n_dropped_ch = C - len(keepc)
    chans = [chans[j] for j in keepc]; Pc = Pc[keepc]; D = D[np.ix_(keepc, keepc)]; C = len(keepc)
    S = {}                                    # S[subject][session_label] = list of (2000, C) z-scored samples
    by_b = {}
    for r in recs: by_b.setdefault(r[0], []).append(r)
    for b0, rr in by_b.items():
        data = np.asarray(root[str(b0)]["data"].oindex[[r[1] for r in rr]], dtype=np.float32)[:, :, keepc]
        for x, (b_, k0, s0, sub, strow, badrow, fname) in zip(data, rr):
            if badrow[keepc].any(): continue
            m2 = re.search(r"ses-([A-Za-z0-9]+)", fname); lab = m2.group(1) if m2 else f"{b_}_{s0}"
            lst_ = S.setdefault(sub, {}).setdefault(lab, [])
            if len(lst_) < 12: lst_.append((x - strow[0][keepc]) / (strow[1][keepc] + 1e-12))
    multi = sorted(s for s, d in S.items() if sum(1 for v in d.values() if len(v) >= 4) >= 2)[:40]
    if len(multi) < 5: return {"code": CODE_VERSION, "dataset": dataset, "error": f"only {len(multi)} people with 2+ sessions", "n_chans": C}
    subs = sorted(S)
    T = np.arange(50, 1950, 25)
    pts = lambda L, cols: np.concatenate([a[T][:, cols] for a in L])
    def r_(y, yh):
        y = y - y.mean(0); yh = yh - yh.mean(0)
        return (y * yh).sum(0) / np.sqrt((y ** 2).sum(0) * (yh ** 2).sum(0) + 1e-12)
    AL = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
    k = max(1, round(0.2 * C))
    masks = [sorted(np.random.default_rng(1000 * k + m).choice(C, k, replace=False).tolist()) for m in range(2)]
    folds = [multi[i::5] for i in range(5)]
    out = []
    for fi, te in enumerate(folds):
        tr = [s for s in subs if s not in te]
        trL = [a for s in tr for v in S[s].values() for a in v]
        for mi, miss in enumerate(masks):
            obs = [j for j in range(C) if j not in miss]
            W = _make_interpolation_matrix(Pc[obs], Pc[miss])
            cross = RidgeCV(alphas=AL).fit(pts(trL, obs), pts(trL, miss))
            for s in te:
                ses = sorted([kk for kk, v in S[s].items() if len(v) >= 4], key=lambda kk: -len(S[s][kk]))[:2]
                B, A = S[s][ses[0]], S[s][ses[1]]
                nc = max(1, len(B) // 4); test = B[nc:]
                xo, ym = pts(test, obs), pts(test, miss); pc = cross.predict(xo).reshape(len(ym), -1)
                rec = {"spline": r_(ym, xo @ W.T), "cross": r_(ym, pc)}
                for tag, cal in [("same", B[:nc]), ("other", A[:nc])]:
                    xc, yc = pts(cal, obs), pts(cal, miss)
                    rec[f"within_{tag}"] = r_(ym, RidgeCV(alphas=AL).fit(xc, yc).predict(xo).reshape(len(ym), -1))
                    res_m = RidgeCV(alphas=AL).fit(xc, yc - cross.predict(xc).reshape(len(yc), -1))
                    rec[f"adapted_{tag}"] = r_(ym, pc + res_m.predict(xo).reshape(len(ym), -1))
                for meth, v in rec.items(): out.append([meth, s, fi, mi, float(np.mean(v))])
    return {"code": CODE_VERSION, "dataset": dataset, "n_chans": C, "n_people_multi": len(multi), "rows": out}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cf, rf = "results/xsession_calls.json", "results/xsession.json"
    if sys.argv[1] == "run":
        ds = sorted(json.load(open("results/corpus_index_summary.json"))["datasets"])
        f = modal.Function.from_name(APP, "run_dataset")
        calls = json.load(open(cf)) if os.path.exists(cf) else {}
        for d in ds:
            if d not in calls: calls[d] = f.spawn(d).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "status":
        calls = json.load(open(cf)); res = json.load(open(rf)) if os.path.exists(rf) else {}; t0 = time.time()
        for d, cid in calls.items():
            if d in res or time.time() - t0 > 30: continue
            try: res[d] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[d] = {"dataset": d, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        json.dump(res, open(rf, "w"))
        ok = [v for v in res.values() if "rows" in v]
        print(f"{len(ok)} with multi-session people, {len(res) - len(ok)} without/errors, {len(calls) - len(res)} pending")
        for v in [v for v in res.values() if "error" in v and "Error" in v["error"]][:5]: print("  ERR", v["dataset"], v["error"][:200])

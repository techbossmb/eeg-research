"""M1 design experiments (inform M2's setup). One Modal call per dataset, same data handling as baselines_modal.py v4.

Data per subject: up to 20 ten-second samples at 200 Hz, two normalisations:
  Z = z-scored per session and channel (as in the baselines); G = per session, one scale for all channels
  (keeps relative channel amplitudes). Hidden channels: ~20% of the montage, 2 masks; 5 folds by subject.
E1 adaptation gap   per test person: first 25% of their samples = calibration, rest = test.
                    cross (ridge_cv on other people) | within (ridge_cv on calibration only) |
                    adapted (cross + ridge_cv fit to cross's residual on calibration) | spline
E2 physics prior    alpha chosen by leave-subject-out CV inside the training people (grid 1..1e6):
                    ridge_loso vs ridge_spline_loso (spline + ridge on spline residual), on new people
E3 time context     ridge_cv with lags {0} | {-5,0,+5} | {-10,-5,0,+5,+10} samples (25 / 50 ms at 200 Hz)
E4 forecasting      all channels h ahead (10 / 100 / 250 ms) from 7 past lags over 240 ms: ridge_cv vs persistence
E6 normalisation    spline and ridge_cv under Z vs G
Metric: Pearson r (per hidden or forecast channel), averaged per subject; per-subject scores returned for paired tests.
  modal deploy design_modal.py ; python3 design_modal.py run ; python3 design_modal.py status
"""
import json, os, re, sys, time
import modal

APP = "eeg-m1-design"
CODE_VERSION = "d2"
image = modal.Image.debian_slim(python_version="3.11").pip_install("zarr>=3.1", "numpy", "scipy", "scikit-learn", "mne", "pandas", "pyarrow")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")
ROOT = "/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr"

@app.function(volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=16384, scaledown_window=2)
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
    Z, G = {}, {}
    by_b = {}
    for r in recs: by_b.setdefault(r[0], []).append(r)
    for b0, rr in by_b.items():
        data = np.asarray(root[str(b0)]["data"].oindex[[r[1] for r in rr]], dtype=np.float32)[:, :, keepc]
        for x, (b_, k0, s0, sub, strow, badrow) in zip(data, rr):
            if badrow[keepc].any() or len(Z.setdefault(sub, [])) >= 20: continue
            mu, sd = strow[0][keepc], strow[1][keepc] + 1e-12
            Z[sub].append((x - mu) / sd); G.setdefault(sub, []).append((x - mu) / np.median(sd))
    subs = sorted(k for k, v in Z.items() if len(v) >= 4)[:40]
    if len(subs) < 5: return {"code": CODE_VERSION, "dataset": dataset, "error": f"only {len(subs)} usable subjects", "n_chans": C}
    Z = {k: np.stack(Z[k]) for k in subs}; G = {k: np.stack(G[k]) for k in subs}          # (n, 2000, C)
    folds = [subs[i::5] for i in range(5)]
    k = max(1, round(0.2 * C))
    masks = [sorted(np.random.default_rng(1000 * k + m).choice(C, k, replace=False).tolist()) for m in range(2)]
    T = np.arange(50, 1950, 25)                                                           # time points (lags fit inside)
    pts = lambda A, lags=(0,), cols=None: np.concatenate([np.concatenate([a[T + l][:, cols] for l in lags], 1) for As in A for a in As])
    def r_(y, yh):
        y = y - y.mean(0); yh = yh - yh.mean(0)
        return (y * yh).sum(0) / np.sqrt((y ** 2).sum(0) * (yh ** 2).sum(0) + 1e-12)
    AL = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
    out = []                                                                              # [exp, method, subject, fold, mask, r]
    add = lambda e, m, s, fi, mi, v: out.append([e, m, s, fi, mi, float(np.mean(v))])
    for fi, te in enumerate(folds):
        tr = [s for s in subs if s not in te]
        for mi, miss in enumerate(masks):
            obs = [j for j in range(C) if j not in miss]
            W = _make_interpolation_matrix(Pc[obs], Pc[miss])
            Xtr, Ytr = pts([Z[s] for s in tr], cols=obs), pts([Z[s] for s in tr], cols=miss)
            cross = RidgeCV(alphas=AL).fit(Xtr, Ytr)
            # E2: alpha by leave-subject-out inside training people
            inner = [tr[i::4] for i in range(4)]
            def loso(prior):
                best, ba = -9, None
                for a in [1, 10, 100, 1e3, 1e4, 1e5, 1e6]:
                    sc = []
                    for iv in inner:
                        it = [s for s in tr if s not in iv]
                        xo, ym = pts([Z[s] for s in it], cols=obs), pts([Z[s] for s in it], cols=miss)
                        off = xo @ W.T if prior else 0
                        mdl = Ridge(alpha=a).fit(xo, ym - off)
                        for s in iv:
                            xv, yv = pts([Z[s]], cols=obs), pts([Z[s]], cols=miss)
                            sc.append(np.mean(r_(yv, mdl.predict(xv).reshape(len(yv), -1) + (xv @ W.T if prior else 0))))
                    if np.mean(sc) > best: best, ba = np.mean(sc), a
                return ba
            a_r, a_rs = loso(False), loso(True)
            r_loso = Ridge(alpha=a_r).fit(Xtr, Ytr); rs_loso = Ridge(alpha=a_rs).fit(Xtr, Ytr - Xtr @ W.T)
            # E3: lags
            lag_models = {}
            for name, lags in [("lag0", (0,)), ("lag25ms", (-5, 0, 5)), ("lag50ms", (-10, -5, 0, 5, 10))]:
                if len(obs) * len(lags) > 1500: continue
                lag_models[name] = (lags, RidgeCV(alphas=AL).fit(pts([Z[s] for s in tr], lags, obs), Ytr))
            # E6: normalisation G
            XtrG, YtrG = pts([G[s] for s in tr], cols=obs), pts([G[s] for s in tr], cols=miss)
            crossG = RidgeCV(alphas=AL).fit(XtrG, YtrG)
            for s in te:
                n = len(Z[s]); nc = max(1, n // 4)
                xo, ym = pts([Z[s][nc:]], cols=obs), pts([Z[s][nc:]], cols=miss)        # test part (E1)
                xc, yc = pts([Z[s][:nc]], cols=obs), pts([Z[s][:nc]], cols=miss)        # calibration part
                pc = cross.predict(xo).reshape(len(ym), -1)
                add("E1", "cross", s, fi, mi, r_(ym, pc))
                add("E1", "within", s, fi, mi, r_(ym, RidgeCV(alphas=AL).fit(xc, yc).predict(xo).reshape(len(ym), -1)))
                res_m = RidgeCV(alphas=AL).fit(xc, yc - cross.predict(xc).reshape(len(yc), -1))
                add("E1", "adapted", s, fi, mi, r_(ym, pc + res_m.predict(xo).reshape(len(ym), -1)))
                add("E1", "spline", s, fi, mi, r_(ym, xo @ W.T))
                xa, ya = pts([Z[s]], cols=obs), pts([Z[s]], cols=miss)                  # all of the test person (E2/E3/E6)
                add("E2", "ridge_cv", s, fi, mi, r_(ya, cross.predict(xa).reshape(len(ya), -1)))
                add("E2", "ridge_loso", s, fi, mi, r_(ya, r_loso.predict(xa).reshape(len(ya), -1)))
                add("E2", "ridge_spline_loso", s, fi, mi, r_(ya, xa @ W.T + rs_loso.predict(xa).reshape(len(ya), -1)))
                add("E2", "spline", s, fi, mi, r_(ya, xa @ W.T))
                for name, (lags, mdl) in lag_models.items():
                    add("E3", name, s, fi, mi, r_(ya, mdl.predict(pts([Z[s]], lags, obs)).reshape(len(ya), -1)))
                xg, yg = pts([G[s]], cols=obs), pts([G[s]], cols=miss)
                add("E6", "ridge_Z", s, fi, mi, r_(ya, cross.predict(xa).reshape(len(ya), -1)))
                add("E6", "ridge_G", s, fi, mi, r_(yg, crossG.predict(xg).reshape(len(yg), -1)))
                add("E6", "spline_Z", s, fi, mi, r_(ya, xa @ W.T))
                add("E6", "spline_G", s, fi, mi, r_(yg, xg @ W.T))
            alog = {"alpha_ridge_loso": a_r, "alpha_ridge_spline_loso": a_rs}
            out.append(["alpha", json.dumps(alog), "", fi, mi, 0.0])
        # E4: forecasting (all channels), once per fold
        if C <= 130:
            Lh = tuple(range(-48, 1, 8))                                                 # 7 lags over 240 ms
            for hname, h in [("10ms", 2), ("100ms", 20), ("250ms", 50)]:
                Tf = np.arange(50, 2000 - h, 25)
                fx = lambda A: np.concatenate([np.concatenate([a[Tf + l] for l in Lh], 1) for As in A for a in As])
                fy = lambda A: np.concatenate([a[Tf + h] for As in A for a in As])
                mdl = RidgeCV(alphas=AL).fit(fx([Z[s] for s in tr]), fy([Z[s] for s in tr]))
                for s in te:
                    y = fy([Z[s]])
                    add("E4", f"ridge_{hname}", s, fi, 0, r_(y, mdl.predict(fx([Z[s]]))))
                    add("E4", f"persist_{hname}", s, fi, 0, r_(y, np.concatenate([a[Tf] for a in Z[s]])))
    return {"code": CODE_VERSION, "dataset": dataset, "n_chans": C, "n_subjects": len(subs), "k": k, "rows": out}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cf, rf = "results/design_calls.json", "results/design.json"
    if sys.argv[1] == "run":
        ds = sorted(json.load(open("results/corpus_index_summary.json"))["datasets"])
        if len(sys.argv) > 2: ds = sys.argv[2].split(",")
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
        ok = [v for v in res.values() if "rows" in v]; bad = [v for v in res.values() if "error" in v]
        print(f"{len(ok)} done, {len(bad)} skipped/errors, {len(calls) - len(res)} pending; versions {sorted({v.get('code') for v in ok})}")
        for v in bad[:5]: print("  -", v["dataset"], v["error"][:200])

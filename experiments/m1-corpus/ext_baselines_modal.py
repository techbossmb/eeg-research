"""M1: baselines on the held-out external datasets (FACED, Sleep-EDF) in /vol/external/<ds>/*.npz.
Same conventions as the corpus experiments: per-recording channel z-score, 8 Hz grid of time points,
5 folds by person, Pearson r per hidden channel averaged per person.
FACED (32 referential ch): hidden 1 / 6 / 16 channels, 4 masks each:
   nearest | spline | ridge_cv | ridge_spline_loso (spline + ridge correction, alpha by leave-person-out CV)
   | adapted (ridge_cv + correction fit on the first 25% of the person's samples; scored on the rest)
Sleep-EDF (2 bipolar ch: Fpz-Cz, Pz-Oz): hide one, predict it from the other:
   copy (other channel) | ridge_cv (cross-person) | adapted (as above)
  modal deploy ext_baselines_modal.py ; python3 ext_baselines_modal.py run ; python3 ext_baselines_modal.py status
"""
import json, os, sys, time
import modal
APP = "eeg-m1-extbaselines"; CODE_VERSION = "xb2"
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy", "scikit-learn", "mne")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")

@app.function(volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=16384, scaledown_window=2)
def run(ds: str):
    import glob, numpy as np
    from sklearn.linear_model import Ridge, RidgeCV
    from mne.channels.interpolation import _make_interpolation_matrix
    files = sorted(glob.glob(f"/vol/external/{ds}/*.npz"))
    # channels present in every recording (some FACED files have 30 of the 32)
    chsets = [list(np.load(f)["channels"]) for f in files]
    common = [c for c in chsets[0] if all(c in cs for cs in chsets)]
    for cs in chsets:
        common = [c for c in common if c in cs]
    X, person = {}, {}
    for f in files:
        z = np.load(f); cl = list(z["channels"]); ix = [cl.index(c) for c in common]
        d = z["data"][:, :, ix]; st = z["stats"][:, ix]
        key = os.path.basename(f)[:-4]; p = key[:5] if ds == "sleepedf" else key
        x = (d - st[0]) / (st[1] + 1e-12)
        X.setdefault(p, []).append(x[:, 50:1950:25])                    # (n, 76, C)
        chans = common; P = z["pos"][ix].astype(float)
    X = {p: np.concatenate(v) for p, v in X.items()}                     # (n_samples, 76, C) per person
    people = sorted(X); C = X[people[0]].shape[2]
    flat = lambda a: a.reshape(-1, a.shape[-1])
    def r_(y, yh):
        y = y - y.mean(0); yh = yh - yh.mean(0)
        return (y * yh).sum(0) / np.sqrt((y ** 2).sum(0) * (yh ** 2).sum(0) + 1e-12)
    AL = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
    folds = [people[i::5] for i in range(5)]
    if ds == "sleepedf":
        masks = {1: [[0], [1]]}
    else:
        A = np.c_[2 * P, np.ones(len(P))]; c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]; Pc = P - c
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        masks = {k: [sorted(np.random.default_rng(1000 * k + m).choice(C, k, replace=False).tolist()) for m in range(4)] for k in (1, 6, 16)}
    rows = []
    for fi, te in enumerate(folds):
        tr = [p for p in people if p not in te]
        Xtr = flat(np.concatenate([X[p] for p in tr]))
        for k, ms in masks.items():
            for mi, miss in enumerate(ms):
                obs = [j for j in range(C) if j not in miss]
                xo_tr, ym_tr = Xtr[:, obs], Xtr[:, miss]
                cross = RidgeCV(alphas=AL).fit(xo_tr, ym_tr)
                if ds != "sleepedf":
                    W = _make_interpolation_matrix(Pc[obs], Pc[miss])
                    inner = [tr[i::4] for i in range(4)]; best, ba = -9, 1e3
                    for a in [1, 10, 100, 1e3, 1e4, 1e5, 1e6]:
                        sc = []
                        for iv in inner:
                            it = flat(np.concatenate([X[p] for p in tr if p not in iv]))
                            mdl = Ridge(alpha=a).fit(it[:, obs], it[:, miss] - it[:, obs] @ W.T)
                            for p in iv:
                                v = flat(X[p]); sc.append(np.mean(r_(v[:, miss], v[:, obs] @ W.T + mdl.predict(v[:, obs]).reshape(len(v), -1))))
                        if np.mean(sc) > best: best, ba = np.mean(sc), a
                    rsl = Ridge(alpha=ba).fit(xo_tr, ym_tr - xo_tr @ W.T)
                for p in te:
                    n = len(X[p]); nc = max(1, n // 4)
                    allp, cal, test = flat(X[p]), flat(X[p][:nc]), flat(X[p][nc:])
                    y = allp[:, miss]; pc = cross.predict(allp[:, obs]).reshape(len(y), -1)
                    res = {"ridge_cv": r_(y, pc)}
                    if ds == "sleepedf":
                        res["copy"] = r_(y, allp[:, obs])
                    else:
                        nn = [obs[int(np.argmin(D[m, obs]))] for m in miss]
                        res["nearest"] = r_(y, allp[:, nn]); res["spline"] = r_(y, allp[:, obs] @ W.T)
                        res["ridge_spline_loso"] = r_(y, allp[:, obs] @ W.T + rsl.predict(allp[:, obs]).reshape(len(y), -1))
                    # same-session adaptation, scored on the later 75%
                    yt = test[:, miss]; pt = cross.predict(test[:, obs]).reshape(len(yt), -1)
                    corr = RidgeCV(alphas=AL).fit(cal[:, obs], cal[:, miss] - cross.predict(cal[:, obs]).reshape(len(cal), -1))
                    res["cross_on_test"] = r_(yt, pt); res["adapted_on_test"] = r_(yt, pt + corr.predict(test[:, obs]).reshape(len(yt), -1))
                    for m, v in res.items(): rows.append([m, k, mi, fi, p, float(np.mean(v))])
    summ = {}
    for m in sorted({r[0] for r in rows}):
        for k in sorted({r[1] for r in rows}):
            v = [r[5] for r in rows if r[0] == m and r[1] == k]
            if v: summ[f"{m}|k={k}"] = float(np.mean(v))
    return {"code": CODE_VERSION, "dataset": ds, "n_people": len(people), "n_chans": C, "channels": chans, "summary": summ, "rows": rows}

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True); cf, rf = "results/extbaseline_calls.json", "results/extbaselines.json"
    if sys.argv[1] == "run":
        calls = json.load(open(cf)) if os.path.exists(cf) else {}
        for d in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["faced", "sleepedf"]):
            if d not in calls: calls[d] = modal.Function.from_name(APP, "run").spawn(d).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(calls)
    elif sys.argv[1] == "status":
        calls = json.load(open(cf)); res = json.load(open(rf)) if os.path.exists(rf) else {}
        for d, cid in calls.items():
            if d in res: continue
            try: res[d] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[d] = {"dataset": d, "error": f"{type(e).__name__}: {str(e)[:400]}"}
        json.dump(res, open(rf, "w"))
        for d, v in res.items():
            print(d, v.get("code"), v.get("n_people"), "people", v.get("n_chans"), "ch") if "summary" in v else print(d, "ERROR", v.get("error"))
            for k2, x in (v.get("summary") or {}).items(): print("   ", k2, round(x, 3))
        print("pending:", [d for d in calls if d not in res])

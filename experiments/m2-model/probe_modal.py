"""Diagnostics after run 2 (CPU only).
  hum(ds):   mains-hum share of power: raw, after the run-2 filter (Butterworth-4 low-pass 45 Hz), after notch candidates.
  nmt(ds):   why NMT (nm000181) fails: positions vs template, units/quantisation, spectrum, autocorrelation,
             reference (common-mode share), correlation-vs-distance, per-channel spline vs ridge, re-reference and
             shuffled-position tests. Run on NMT and comparison datasets with the same channel count.
  modal deploy probe_modal.py ; python3 probe_modal.py run ; python3 probe_modal.py status
"""
import json, os, sys, time
import modal
APP = "eeg-m2-probe"; CODE_VERSION = "p1"
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy", "scipy", "pandas", "pyarrow", "zarr>=3.1", "mne", "scikit-learn")
         .add_local_file("m2_data.py", "/root/m2_data.py").add_local_file("m2_model.py", "/root/m2_model.py")
         .add_local_file("m2_eval.py", "/root/m2_eval.py"))
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")

def filters():
    from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt, tf2sos
    import numpy as np
    lp4 = butter(4, 45, fs=200, output="sos"); lp8 = butter(8, 45, fs=200, output="sos")
    notch = np.concatenate([tf2sos(*iirnotch(f, 30, fs=200)) for f in (50, 60)])
    return {"raw": lambda x: x, "lp45_b4 (run2)": lambda x: sosfiltfilt(lp4, x, axis=-1),
            "notch50/60 + lp45_b4": lambda x: sosfiltfilt(lp4, sosfiltfilt(notch, x, axis=-1), axis=-1),
            "notch50/60 + lp45_b8": lambda x: sosfiltfilt(lp8, sosfiltfilt(notch, x, axis=-1), axis=-1)}

def hum_share(x):
    import numpy as np
    from scipy.signal import welch
    f, P = welch(x, fs=200, nperseg=400, axis=-1); P = P.reshape(-1, P.shape[-1])
    band = ((f >= 48) & (f <= 52)) | ((f >= 58) & (f <= 62))
    return float(np.median(P[:, band].sum(1) / P.sum(1)))

@app.function(volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=16384, scaledown_window=2)
def hum(ds: str):
    import numpy as np
    from m2_eval import load_people
    people, chans = load_people(ds, np.random.default_rng(0))
    raw = np.stack([r for p in people for r in p["raw"]])            # (n, C, 2000) µV
    return {"code": CODE_VERSION, "dataset": ds, "hum_share": {k: hum_share(f(raw)) for k, f in filters().items()}}

@app.function(volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=16384, scaledown_window=2)
def nmt(ds: str):
    import numpy as np, mne
    from scipy.signal import welch
    from sklearn.linear_model import Ridge
    from mne.channels.interpolation import _make_interpolation_matrix
    from m2_eval import load_people
    from m2_data import sphere_centre
    people, chans = load_people(ds, np.random.default_rng(0))
    out = {"code": CODE_VERSION, "dataset": ds, "channels": [str(c) for c in chans], "n_people": len(people)}
    P = people[0]["pos"]; C = len(chans)
    # 1. positions vs MNE template (by name, case-insensitive)
    tpl = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]; tl = {k.lower(): v for k, v in tpl.items()}
    out["pos_vs_template_cm"] = {str(c): (round(float(np.linalg.norm(P[i] - tl[str(c).lower()]) * 100), 2) if str(c).lower() in tl else None) for i, c in enumerate(chans)}
    out["pos_same_across_people"] = bool(all(np.allclose(p["pos"], P) for p in people))
    # 2. units / quantisation (raw µV)
    raw = np.stack([r for p in people for r in p["raw"]])            # (n, C, 2000)
    sd = raw.std(-1).mean(0); out["raw_sd_uV_per_channel"] = dict(zip(map(str, chans), np.round(sd, 4).tolist()))
    steps = []
    for c in range(C):
        u = np.unique(raw[:, c]); d = np.diff(u); steps.append(float(np.median(d[d > 0])) if (d > 0).any() else 0.0)
    out["quant_step_over_sd"] = float(np.median(np.array(steps) / (sd + 1e-12)))
    out["unique_values_per_sample_channel"] = float(np.median([len(np.unique(raw[i, c])) for i in range(0, len(raw), 7) for c in range(C)]))
    # 3. spectrum (raw), band shares
    f, Pw = welch(raw, fs=200, nperseg=400, axis=-1); Pm = Pw.mean((0, 1)); tot = Pm[(f >= 0.5)].sum()
    bands = {"delta 0.5-4": (0.5, 4), "theta 4-8": (4, 8), "alpha 8-13": (8, 13), "beta 13-30": (13, 30), "gamma 30-45": (30, 45), ">45": (45, 101)}
    out["band_share_raw"] = {k: round(float(Pm[(f >= a) & (f < b)].sum() / tot), 4) for k, (a, b) in bands.items()}
    out["psd_log10_at"] = {str(int(fr)): round(float(np.log10(Pm[f == fr][0] + 1e-30)), 2) for fr in (1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 90)}
    # z-scored, filtered windows used by the eval
    X = np.stack([x for p in people for x in p["x"]])                 # (n, C, 2000)
    pid = np.concatenate([[i] * len(p["x"]) for i, p in enumerate(people)])
    # 4. autocorrelation at lags (filtered)
    ac = lambda L: float(np.mean([np.corrcoef(X[i, c, :-L], X[i, c, L:])[0, 1] for i in range(len(X)) for c in range(C)]))
    out["autocorr"] = {f"{L * 5}ms": round(ac(L), 3) for L in (1, 2, 5, 10, 25, 50)}
    # 5. reference: share of variance in the common (channel-mean) signal, raw and filtered
    cm = lambda A: float(np.mean(A.mean(1).var(-1) / A.var(-1).mean(1)))
    out["common_mode_share"] = {"filtered": round(cm(X), 3)}
    # 6. correlation vs distance (filtered)
    R = np.mean([np.corrcoef(x) for x in X], 0); D = np.linalg.norm(P[:, None] - P[None], axis=-1) * 100
    iu = np.triu_indices(C, 1); out["corr_vs_dist"] = {"spearman": float(__import__("scipy").stats.spearmanr(D[iu], R[iu])[0]),
        "mean_corr_by_dist_cm": {f"{a}-{b}": round(float(R[iu][(D[iu] >= a) & (D[iu] < b)].mean()), 3) for a, b in ((0, 4), (4, 7), (7, 10), (10, 14), (14, 30)) if ((D[iu] >= a) & (D[iu] < b)).any()}}
    out["corr_matrix"] = np.round(R, 2).tolist()
    # 7. leave-one-channel-out: spline vs ridge (leave-person-out), as given / CAR / shuffled positions
    def r_(y, yh):
        y = y - y.mean(); yh = yh - yh.mean(); return float((y * yh).sum() / np.sqrt((y ** 2).sum() * (yh ** 2).sum() + 1e-12))
    pc = P - sphere_centre(P)
    def loo(Xv, pcv):
        sp, rd = [], []
        for c in range(C):
            o = np.array([j for j in range(C) if j != c]); W = _make_interpolation_matrix(pcv[o], pcv[[c]])
            sp.append(np.mean([r_(Xv[i, c], (W @ Xv[i, o])[0]) for i in range(len(Xv))]))
            rr = []
            for q in np.unique(pid):
                tr, te = pid != q, pid == q
                A = Xv[tr][:, o].transpose(0, 2, 1).reshape(-1, C - 1); y = Xv[tr][:, c].reshape(-1)
                m = Ridge(alpha=100).fit(A[::4], y[::4]); rr.append(np.mean([r_(Xv[i, c], m.predict(Xv[i, o].T)) for i in np.where(te)[0]]))
            rd.append(float(np.mean(rr)))
        return {"spline": dict(zip(map(str, chans), np.round(sp, 3).tolist())), "ridge": dict(zip(map(str, chans), np.round(rd, 3).tolist())),
                "spline_mean": round(float(np.mean(sp)), 3), "ridge_mean": round(float(np.mean(rd)), 3)}
    out["loo_as_given"] = loo(X, pc)
    Xc = X - X.mean(1, keepdims=True); Xc = Xc / (Xc.std(-1, keepdims=True) + 1e-6)
    out["loo_car"] = loo(Xc, pc); out["common_mode_share"]["after_car"] = round(cm(Xc), 3)
    rng = np.random.default_rng(1); sh = [loo(X, pc[rng.permutation(C)])["spline_mean"] for _ in range(3)]
    out["spline_shuffled_positions_mean"] = round(float(np.mean(sh)), 3)
    # 8. ridge weights: which channels predict each channel (top 3 by |w|), as given
    W = {}
    for c in range(C):
        o = np.array([j for j in range(C) if j != c]); A = X[:, o].transpose(0, 2, 1).reshape(-1, C - 1)
        w = Ridge(alpha=100).fit(A[::4], X[:, c].reshape(-1)[::4]).coef_
        W[str(chans[c])] = [(str(chans[o[j]]), round(float(w[j]), 2)) for j in np.argsort(-np.abs(w))[:3]]
    out["ridge_top_weights"] = W
    return out

if __name__ == "__main__":
    cf, rf = "results/probe_calls.json", "results/probe.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run":
        for ds in ["ds005262", "nm000244", "ds005505", "ds004706", "nm000181", "faced"]:
            k = f"hum/{ds}"
            if k not in calls: calls[k] = modal.Function.from_name(APP, "hum").spawn(ds).object_id
        for ds in ["nm000181", "ds002721", "ds004706"]:
            k = f"nmt/{ds}"
            if k not in calls: calls[k] = modal.Function.from_name(APP, "nmt").spawn(ds).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "status":
        res = json.load(open(rf)) if os.path.exists(rf) else {}; t0 = time.time()
        for k, cid in calls.items():
            if k in res or time.time() - t0 > 30: continue
            try: res[k] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[k] = {"error": f"{type(e).__name__}: {str(e)[:600]}"}
        json.dump(res, open(rf, "w"), indent=1); print("done:", sorted(res), "pending:", [k for k in calls if k not in res])

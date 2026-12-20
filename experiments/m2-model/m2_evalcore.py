"""Evaluation core (no Modal): used by m2_eval.py (Modal) and m2_eval_local.py (any machine).
M2 evaluation on held-out data (8 held-out corpus datasets, FACED, Sleep-EDF), never seen in training.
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
"""
import json, os, re, sys, time, ast
CODE_VERSION = "ev4-notch"
HOLDOUT = ["ds004706", "nm000181", "ds002721", "ds005262", "nm000244", "ds005505", "ds003004", "nm000250"]

OPTS = set()

def filt(x):
    """v4 cleaning of raw µV (..., T) at 200 Hz: notch 50 + 60 Hz, then Butterworth-8 low-pass at 45 Hz, zero-phase."""
    import numpy as np
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
    if "lp4" in OPTS: return sosfiltfilt(butter(4, 45, fs=200, output="sos"), x, axis=-1)
    notch = np.concatenate([tf2sos(*iirnotch(f, 30, fs=200)) for f in (50, 60)])
    return sosfiltfilt(butter(8, 45, fs=200, output="sos"), sosfiltfilt(notch, x, axis=-1), axis=-1)

def duplicate_channels(raw_people):
    """Indices of channels that are (near-)exact copies of an earlier channel (|r| > 0.999 on raw data)."""
    import numpy as np
    a = np.concatenate([np.concatenate(r, 1) for r in raw_people], 1); R = np.corrcoef(a)
    return [j for j in range(len(R)) if any(abs(R[i, j]) > 0.999 for i in range(j))]

def refilter(people, raw_people):
    """v4: clean raw µV per 10-s sample (filt), drop duplicate channels, optional CAR, z-score per person/channel, clip."""
    import numpy as np
    dup = duplicate_channels(raw_people); keep = [c for c in range(len(raw_people[0][0])) if c not in dup]
    for p, raw in zip(people, raw_people):
        for k in ("pos", "pc", "pos_ref"): p[k] = p[k][keep]
        raw = [r[keep] for r in raw]
        f = [filt(r) for r in raw]
        if "car" in OPTS: f = [r - r.mean(0, keepdims=True) for r in f]
        if "bp" in OPTS:                                # NMT-like spectrum test: clinical-style 1.5-35 Hz band-pass
            from scipy.signal import butter, sosfiltfilt
            f = [sosfiltfilt(butter(4, [1.5, 35], btype="band", fs=200, output="sos"), r, axis=-1) for r in f]
        a = np.concatenate(f, 1)
        mu, sd = a.mean(1, keepdims=True), a.std(1, keepdims=True) + 1e-6
        p["x"] = [np.clip((x - mu) / sd, -10, 10).astype(np.float32) for x in f]; p["raw"] = raw
    return people, keep

def load_people(ds, rng, max_people=20, max_samples=6, maxc=32, root="/vol", evalset_dir=None):
    """-> list of people: {"x": [(C, 2000) z-scored samples], "pos", "pc", "pos_ref"}, channel names.
    With evalset_dir, reads the frozen selection written by export_evalset (no corpus needed)."""
    if evalset_dir and os.path.exists(f"{evalset_dir}/{ds}.npz"):
        people, raws, chans = read_evalset(f"{evalset_dir}/{ds}.npz")
        people, keep = refilter(people, raws); return people, [chans[i] for i in keep]
    people, raws, chans = select_people(ds, rng, max_people, max_samples, maxc, root)
    people, keep = refilter(people, raws); return people, [chans[i] for i in keep]

def select_people(ds, rng, max_people=20, max_samples=6, maxc=32, root="/vol"):
    """Pick people/samples/channels from the corpus or external sets -> (people, raw µV samples, channel names)."""
    import numpy as np, glob
    from m2_data import sphere_centre
    people, raws = [], []
    if ds in ("faced", "sleepedf"):
        files = sorted(glob.glob(f"{root}/external/{ds}/*.npz"))
        chsets = [list(np.load(f)["channels"]) for f in files]; common = [c for c in chsets[0] if all(c in s for s in chsets)]
        by = {}
        for f in files:
            key = os.path.basename(f)[:-4]; by.setdefault(key[:5] if ds == "sleepedf" else key, []).append(f)
        for p in sorted(by)[:max_people]:
            z = np.load(by[p][0]); cl = list(z["channels"]); ix = [cl.index(c) for c in common]
            st = z["stats"][:, ix]; d = z["data"][:, :, ix]
            pick = rng.choice(len(d), min(max_samples, len(d)), replace=False)
            xs = [np.clip((d[i] - st[0]) / (st[1] + 1e-6), -10, 10).T.astype(np.float32) for i in sorted(pick)]
            P = z["pos"][ix].astype(np.float64); R = z["pos_ref"][ix].astype(np.float64)
            pc = P - sphere_centre(P) if np.isnan(R).all() else np.full_like(P, np.nan)
            people.append({"x": xs, "pos": P, "pc": pc, "pos_ref": R}); raws.append([d[i].T.astype(np.float64) for i in sorted(pick)])
        return people, raws, list(common)
    import pandas as pd, zarr
    idx = pd.read_parquet(f"{root}/index/samples.parquet"); idx = idx[idx.dataset == ds]
    root = zarr.open_group(f"{root}/eegdash-corpus-v0/eegdash-corpus-v0.zarr", mode="r")
    lst = lambda v: v if isinstance(v, list) else ast.literal_eval(v)
    groups = {}
    for b, n in idx.groupby("bucket").size().items(): groups.setdefault(tuple(lst(root[str(b)].attrs["channels"])), []).append(int(b))
    chans, bks = max(groups.items(), key=lambda kv: sum((idx.bucket == b).sum() for b in kv[1]))
    recs = {}
    for b in bks:
        g = root[str(b)]; st = np.asarray(g["stats"][...], dtype=np.float32); sess = lst(g.attrs["sessions"])
        sd = st[:, 1, :]; med = np.median(sd, 1, keepdims=True) + 1e-12; bad = (sd < 0.05 * med) | (sd > 20 * med)
        for k, s in zip(idx[idx.bucket == b]["sample"], idx[idx.bucket == b].session):
            m = re.search(r"sub-([A-Za-z0-9]+)", sess[s]["file"]); p = m.group(1) if m else f"{b}_{s}"
            recs.setdefault((p, b, s), []).append(int(k))
        P = np.asarray(g["positions"][...], dtype=np.float64)
        groups[("meta", b)] = (g, st, bad, P)
    badall = np.array([groups[("meta", b)][2][s] for (p, b, s) in recs])
    good = np.where(badall.mean(0) <= 0.10)[0]
    ch = np.sort(rng.choice(good, min(maxc, len(good)), replace=False))
    seen = set()
    for (p, b, s), ks in sorted(recs.items(), key=lambda kv: -len(kv[1])):
        if p in seen or len(people) >= max_people: continue
        g, st, bad, P = groups[("meta", b)]
        if bad[s][ch].any() or len(ks) < 2: continue
        seen.add(p); ks = sorted(rng.choice(ks, min(max_samples, len(ks)), replace=False).tolist())
        data = np.asarray(g["data"].oindex[ks], dtype=np.float32)[:, :, ch]
        xs = [np.clip((x - st[s, 0, ch]) / (st[s, 1, ch] + 1e-6), -10, 10).T for x in data]
        Pc = P[ch]; people.append({"x": xs, "pos": Pc, "pc": Pc - sphere_centre(P)[None] * 0 - (sphere_centre(P)), "pos_ref": np.full((len(ch), 3), np.nan)})
        raws.append([x.T.astype(np.float64) for x in data])
    return people, raws, [chans[i] for i in ch]

def write_evalset(path, people, raws, chans):
    """Freeze one dataset's evaluation selection (raw µV + geometry) so evaluation runs anywhere."""
    import numpy as np
    arrs = {"chans": np.array([str(c) for c in chans]), "n_people": np.array(len(people))}
    for i, (p, r) in enumerate(zip(people, raws)):
        arrs[f"p{i}_raw"] = np.stack(r).astype(np.float32)
        for k in ("pos", "pc", "pos_ref"): arrs[f"p{i}_{k}"] = np.asarray(p[k], dtype=np.float64)
    np.savez_compressed(path, **arrs)

def read_evalset(path):
    import numpy as np
    z = np.load(path); n = int(z["n_people"]); people, raws = [], []
    for i in range(n):
        people.append({k: z[f"p{i}_{k}"] for k in ("pos", "pc", "pos_ref")})
        raws.append([x.astype(np.float64) for x in z[f"p{i}_raw"]])
    return people, raws, list(z["chans"])

def evaluate_core(ckpt_path, ds, opts="", run="", device=None, root="/vol", evalset_dir=None):
    OPTS.clear(); OPTS.update(o for o in opts.split(",") if o)
    import numpy as np, torch
    import m2_data as D
    from m2_model import M2
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    people, chans = load_people(ds, rng, root=root, evalset_dir=evalset_dir)
    if len(people) < 4: return {"code": CODE_VERSION, "dataset": ds, "error": f"only {len(people)} people"}
    C = len(chans); W, NPATCH = D.WIN, D.NP
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False); from m2_model import SIZES  # our own checkpoints
    model = M2(**SIZES[ck.get("size", "S")], **ck.get("model_kw", {})).to(dev).eval(); model.load_state_dict(ck["model"])
    k = max(1, round(0.2 * C)); masks = [np.sort(np.random.default_rng(1000 * k + m).choice(C, k, replace=False)) for m in range(2)]
    def windows(p):                                   # (target window, calib window) pairs: calib from another sample
        out = []
        for i, x in enumerate(p["x"]):
            xc = p["x"][(i + 1) % len(p["x"])]
            for t in range(0, 2000 - W + 1, W): tc = min(t, 2000 - D.CWIN); out.append((x[:, t:t + W], xc[:, tc:tc + D.CWIN]))
        return out
    def run_model(items, no_calib):
        res = []
        for a in range(0, len(items), 64):
            b = D.collate(items[a:a + 64]); bt = {kk: torch.as_tensor(v).to(dev) for kk, v in b.items() if hasattr(v, "shape")}
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                mean, logvar = model(bt, no_calib=no_calib)
            res.append((mean.float().cpu().numpy()[:, :C], logvar.float().cpu().numpy()[:, :C]))
        return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])
    def r_(y, yh):
        y = y - y.mean(0); yh = yh - yh.mean(0)
        return (y * yh).sum(0) / np.sqrt((y ** 2).sum(0) * (yh ** 2).sum(0) + 1e-12)
    from scipy.signal import butter, sosfiltfilt, welch
    SOS = butter(4, 40, fs=200, output="sos")
    def lp(a):                                          # (n_windows*400, k) -> same, low-passed at 40 Hz per 2-s window
        return sosfiltfilt(SOS, a.reshape(-1, W, a.shape[-1]), axis=1).reshape(a.shape)
    # mains-hum share of power (48-52 Hz + 58-62 Hz) in this dataset's signals
    f_, Pw = welch(np.concatenate([np.concatenate(p["raw"], 1) for p in people], 1), fs=200, nperseg=400, axis=1)
    hum = float(np.median(Pw[:, ((f_ >= 48) & (f_ <= 52)) | ((f_ >= 58) & (f_ <= 62))].sum(1) / Pw.sum(1)))
    out = {"spatial": {}, "forecast": {}, "hum_power_share": hum}
    # ---- spatial
    for mi, miss in enumerate(masks):
        hc = np.zeros(C, bool); hc[miss] = True; hp = np.repeat(hc[:, None], NPATCH, 1)
        per = {m: [] for m in ["spline", "ridge_spline", "m2_nocalib", "m2_calib", "lp_spline", "lp_ridge_spline", "lp_m2_calib"]}; cov1, cov2 = [], []
        P_pred = {}
        for pi, p in enumerate(people):
            items = [D.to_tokens({"x": xt, "calib": xc, "pos": p["pos"], "pc": p["pc"], "pos_ref": p["pos_ref"]}, rng, mask=(hc, hp, "spatial"))
                     for xt, xc in windows(p)]
            y = np.concatenate([it["target"][miss].reshape(len(miss), -1) for it in items], 1).T          # (T, k)
            pr = np.concatenate([it["prior"][miss].reshape(len(miss), -1) for it in items], 1).T
            obs = np.concatenate([it["target"][~hc].reshape((~hc).sum(), -1) for it in items], 1).T
            m0, _ = run_model(items, True); m1, lv = run_model(items, False)
            g = lambda a: a[:, miss].transpose(1, 0, 2, 3).reshape(len(miss), -1).T
            P_pred[pi] = (y, pr, obs)
            per["spline"].append(r_(y, pr)); per["m2_nocalib"].append(r_(y, g(m0))); per["m2_calib"].append(r_(y, g(m1)))
            per["lp_spline"].append(r_(lp(y), lp(pr))); per["lp_m2_calib"].append(r_(lp(y), lp(g(m1))))
            sd = np.exp(0.5 * g(lv)); e = np.abs(y - g(m1)); cov1.append((e < sd).mean()); cov2.append((e < 2 * sd).mean())
        # spline + ridge correction, alpha by leave-person-out CV, trained on the other people of this dataset
        for pi in P_pred:
            tr = [q for q in P_pred if q != pi]; best, ba = -9, 100.0
            for a in [1, 10, 100, 1e3, 1e4, 1e5, 1e6]:
                sc = []
                for v in tr[::max(1, len(tr) // 4)][:4]:
                    it = [q for q in tr if q != v]
                    Xo = np.concatenate([P_pred[q][2] for q in it]); Yr = np.concatenate([P_pred[q][0] - P_pred[q][1] for q in it])
                    mdl = Ridge(alpha=a).fit(Xo, Yr); sc.append(np.mean(r_(P_pred[v][0], P_pred[v][1] + mdl.predict(P_pred[v][2]).reshape(len(P_pred[v][0]), -1))))
                if np.mean(sc) > best: best, ba = np.mean(sc), a
            Xo = np.concatenate([P_pred[q][2] for q in tr]); Yr = np.concatenate([P_pred[q][0] - P_pred[q][1] for q in tr])
            mdl = Ridge(alpha=ba).fit(Xo, Yr)
            y, pr, obs = P_pred[pi]; rp = pr + mdl.predict(obs).reshape(len(y), -1)
            per["ridge_spline"].append(r_(y, rp)); per["lp_ridge_spline"].append(r_(lp(y), lp(rp)))
        out["spatial"][mi] = {m: [float(np.mean(v)) for v in vals] for m, vals in per.items()}
        out["spatial"][mi]["cover1"] = float(np.mean(cov1)); out["spatial"][mi]["cover2"] = float(np.mean(cov2))
    # ---- forecast: last patch (0.25 s) of all channels
    hp = np.zeros((C, NPATCH), bool); hp[:, -1] = True
    fp = {"persistence": [], "ridge_ar": [], "m2_calib": [], "lp_persistence": [], "lp_ridge_ar": [], "lp_m2_calib": []}
    # ridge AR baseline: next 50 samples of a channel from its previous 100, one model pooled over channels,
    # trained on the other people of this dataset (alpha by an inner leave-person-out split)
    AR = 100
    def ar_xy(p):
        X, Y = [], []
        for xt, _ in windows(p):
            X.append(xt[:, W - D.PATCH - AR:W - D.PATCH]); Y.append(xt[:, W - D.PATCH:])
        return np.concatenate(X), np.concatenate(Y)                      # (n*C, AR), (n*C, 50)
    ARXY = [ar_xy(p) for p in people]
    def ar_fit(idx, a): return Ridge(alpha=a).fit(np.concatenate([ARXY[q][0] for q in idx]), np.concatenate([ARXY[q][1] for q in idx]))
    for pi in range(len(people)):
        tr = [q for q in range(len(people)) if q != pi]; va = tr[::max(1, len(tr) // 4)][:4]; it = [q for q in tr if q not in va]
        sc = {a: np.mean([np.mean(r_(ARXY[v][1].reshape(-1, C, D.PATCH).transpose(0, 2, 1).reshape(-1, C),
                                      ar_fit(it, a).predict(ARXY[v][0]).reshape(-1, C, D.PATCH).transpose(0, 2, 1).reshape(-1, C))) for v in va])
              for a in [1, 10, 100, 1e3, 1e4]}
        people[pi]["ar"] = ar_fit(tr, max(sc, key=sc.get))
    for p in people:
        items = [D.to_tokens({"x": xt, "calib": xc, "pos": p["pos"], "pc": p["pc"], "pos_ref": p["pos_ref"]}, rng, mask=(np.zeros(C, bool), hp, "forecast"))
                 for xt, xc in windows(p)]
        y = np.concatenate([it["target"][:, -1] for it in items], 1).T; pr = np.concatenate([it["prior"][:, -1] for it in items], 1).T
        m1, _ = run_model(items, False); pm = np.concatenate(list(m1[:, :, -1]), 1).T
        fp["persistence"].append(r_(y, pr)); fp["m2_calib"].append(r_(y, pm))
        Xa, _ = ar_xy(p); pa = p["ar"].predict(Xa).reshape(-1, C, D.PATCH)                    # (n, C, 50)
        fp["ridge_ar"].append(r_(y, pa.transpose(0, 2, 1).reshape(-1, C)))
        # low-passed: filter whole 2-s windows (true past + forecast) then score the last 0.25 s
        full_t = np.stack([it["target"].reshape(C, -1).T for it in items])                       # (n, 400, C)
        full_p = full_t.copy(); full_p[:, -D.PATCH:] = np.stack([it["prior"].reshape(C, -1).T for it in items])[:, -D.PATCH:]
        full_m = full_t.copy(); full_m[:, -D.PATCH:] = np.transpose(m1[:, :, -1], (0, 2, 1))
        f = lambda a: sosfiltfilt(SOS, a, axis=1)[:, -D.PATCH:].reshape(-1, C)
        full_a = full_t.copy(); full_a[:, -D.PATCH:] = pa.transpose(0, 2, 1)
        fp["lp_persistence"].append(r_(f(full_t), f(full_p))); fp["lp_m2_calib"].append(r_(f(full_t), f(full_m))); fp["lp_ridge_ar"].append(r_(f(full_t), f(full_a)))
    out["forecast"] = {m: float(np.mean([np.mean(v) for v in vals])) for m, vals in fp.items()}
    summ = {m: float(np.mean([np.mean(out["spatial"][mi][m]) for mi in out["spatial"]])) for m in ["spline", "ridge_spline", "m2_nocalib", "m2_calib", "cover1", "cover2", "lp_spline", "lp_ridge_spline", "lp_m2_calib"]}
    summ["hum_power_share"] = out["hum_power_share"]
    return {"code": CODE_VERSION, "opts": opts, "channels": [str(c) for c in chans], "run": run, "step": int(ck["step"]), "dataset": ds, "n_people": len(people), "n_chans": C, "k_hidden": k,
            "summary": summ, "forecast": out["forecast"], "detail": out}


"""M2 data: random training examples from the EEGDash corpus slice on the Modal Volume.

Each example = one session's montage, a random subset of up to MAXC good channels, two 2-s windows (200 Hz):
  calibration window  (another 10-s sample of the same session when available; all channels visible)
  target window       (masked: hidden channels, or the last 1/2/4 patches of all channels = forecasting)
Signals are z-scored per session and channel with the corpus's stored stats, clipped to +/-10.
For hidden channels the input value is a physics prior: spherical spline from the visible channels
(spatial masks) or persistence of the last visible value (forecast masks); the model predicts a correction.
"""
import ast, random
import numpy as np

ROOT = "/vol/eegdash-corpus-v0/eegdash-corpus-v0.zarr"
FS, WIN, PATCH = 200, 400, 50            # 2-s target windows, 0.25-s patches -> 8 patches
NP = WIN // PATCH
CWIN = 800                                # v2: 4-s calibration window (16 patches)
NPC = CWIN // PATCH
MAXC = 32

def lst(v): return v if isinstance(v, list) else ast.literal_eval(v)

def sphere_centre(P):
    A = np.c_[2 * P, np.ones(len(P))]; return np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0][:3]

class Corpus:
    """Lazy per-bucket metadata cache + sample reader."""
    def __init__(self, index_path="/vol/index/samples.parquet", split="train", seed=0):
        import pandas as pd, zarr
        idx = pd.read_parquet(index_path)
        idx = idx[~idx.holdout] if split == "train" else idx[idx.holdout]
        self.idx = idx.reset_index(drop=True)
        self.root = zarr.open_group(ROOT, mode="r")
        self.meta = {}
        # sampling weight per dataset: equal hours per dataset, capped (PEERS etc. don't dominate)
        n_ds = self.idx.groupby("dataset").size()
        w = 1.0 / n_ds.clip(upper=n_ds.median() * 4).reindex(self.idx.dataset).values
        self.p = w / w.sum()
        self.by_session = self.idx.groupby(["bucket", "session"]).indices
        self.rng = np.random.default_rng(seed)

    def bucket(self, b):
        if b not in self.meta:
            g = self.root[str(b)]
            st = np.asarray(g["stats"][...], dtype=np.float32)
            sd = st[:, 1, :]; med = np.median(sd, 1, keepdims=True) + 1e-12
            P = np.asarray(g["positions"][...], dtype=np.float64)
            self.meta[b] = {"g": g, "stats": st, "bad": (sd < 0.05 * med) | (sd > 20 * med),
                            "pos": P, "pc": P - sphere_centre(P), "chans": lst(g.attrs["channels"])}
        return self.meta[b]

    def read(self, b, k):
        return np.asarray(self.meta[b]["g"]["data"][k], dtype=np.float32)          # (2000, C)

    def example(self):
        i = int(self.rng.choice(len(self.idx), p=self.p)); row = self.idx.iloc[i]
        b, k, s = int(row.bucket), int(row["sample"]), int(row.session)
        m = self.bucket(b)
        good = np.where(~m["bad"][s])[0]
        if len(good) < 4: return None
        ch = np.sort(self.rng.choice(good, min(MAXC, len(good)), replace=False))
        mu, sd = m["stats"][s, 0, ch], m["stats"][s, 1, ch] + 1e-6
        z = lambda x: np.clip((x[:, ch] - mu) / sd, -10, 10).T.astype(np.float32)    # (C, T)
        x = z(self.read(b, k))
        same = [j for j in self.by_session[(b, s)] if j != i]
        if same:
            xc = z(self.read(b, int(self.idx.iloc[int(self.rng.choice(same))]["sample"])))
        else:
            xc = x
        t0 = int(self.rng.integers(0, 2000 - WIN)); tc = int(self.rng.integers(0, 2000 - WIN))
        if xc is x:                                   # same 10-s sample: use non-overlapping windows
            t0, tc = (0, 2000 - WIN) if self.rng.random() < 0.5 else (2000 - WIN, 0)
        return {"x": x[:, t0:t0 + WIN], "calib": xc[:, tc:tc + WIN], "pos": m["pos"][ch], "pc": m["pc"][ch],
                "pos_ref": np.full((len(ch), 3), np.nan), "dataset": row.dataset}

def make_mask(C, rng, p_forecast=0.3):
    """Returns (hidden channel bool (C,), hidden patch bool (C, NP), mode)."""
    if rng.random() < p_forecast:
        f = int(rng.choice([1, 2, 4])); hp = np.zeros((C, NP), bool); hp[:, NP - f:] = True
        return np.zeros(C, bool), hp, "forecast"
    k = int(rng.integers(1, max(2, C // 2 + 1))); hc = np.zeros(C, bool); hc[rng.choice(C, k, replace=False)] = True
    return hc, np.repeat(hc[:, None], NP, 1), "spatial"

def prior(x, pc, hc, hp, mode):
    """Physics prior for hidden cells: spline (spatial) or persistence (forecast)."""
    from mne.channels.interpolation import _make_interpolation_matrix
    out = x.copy()
    if mode == "spatial":
        obs = ~hc
        if obs.sum() >= 3 and not np.isnan(pc).any():
            W = _make_interpolation_matrix(pc[obs], pc[hc]); out[hc] = W @ x[obs]
        else:
            out[hc] = 0.0
    else:
        first = int(np.argmax(hp[0])); last = x[:, first * PATCH - 1:first * PATCH]
        out[:, first * PATCH:] = last
    return out

CAL_LAMBDA = 0.05     # ridge penalty for the calibration prior, relative to the mean visible-channel variance

def calib_prior(x, xc, pc, hc, pr):
    """Same-session linear prior for hidden channels, fitted on the CALIBRATION window only (all channels visible there):
    spline prediction + a ridge correction mapping visible channels to the spline's residual (the M1 bar's form,
    'ridge shrunk toward spline', but fitted per session on the 4-s clip). Falls back to the spline prior."""
    obs = ~hc
    if obs.sum() < 3 or np.isnan(pc).any(): return pr
    from mne.channels.interpolation import _make_interpolation_matrix
    W = _make_interpolation_matrix(pc[obs], pc[hc])
    Xo = xc[obs].astype(np.float64); R = xc[hc] - W @ Xo                       # residual of spline on the calibration clip
    G = Xo @ Xo.T; lam = CAL_LAMBDA * np.trace(G) / max(1, obs.sum())
    B = np.linalg.solve(G + lam * np.eye(len(G)), Xo @ R.T).T                  # (k, n_obs)
    out = pr.copy(); out[hc] = pr[hc] + (B @ x[obs]).astype(pr.dtype)
    return out

def to_tokens(ex, rng, p_forecast=0.3, mask=None):
    """Build model inputs for one example. Returns dict of arrays (C channels, 2*NP tokens per channel)."""
    x, xc = ex["x"], ex["calib"]; C = x.shape[0]
    hc, hp, mode = mask if mask is not None else make_mask(C, rng, p_forecast)
    pr = prior(x, ex["pc"], hc, hp, mode)
    xin = np.where(np.repeat(hp, PATCH, 1), pr, x)
    prc = calib_prior(x, xc, ex["pc"], hc, pr) if mode == "spatial" else pr
    return {"inp": xin.reshape(C, NP, PATCH), "calib": xc.reshape(C, xc.shape[1] // PATCH, PATCH), "target": x.reshape(C, NP, PATCH),
            "prior": pr.reshape(C, NP, PATCH), "prior_cal": prc.reshape(C, NP, PATCH), "hidden": hp, "pos": ex["pos"].astype(np.float32),
            "pos_ref": np.nan_to_num(ex["pos_ref"], nan=0.0).astype(np.float32),
            "is_bipolar": (~np.isnan(ex["pos_ref"][:, 0])).astype(np.float32), "mode": mode}

def collate(items, maxc=None):
    """Pad channels to the batch max; returns numpy arrays."""
    B = len(items); C = maxc or max(it["inp"].shape[0] for it in items)
    out = {k: np.zeros((B, C) + items[0][k].shape[1:], np.float32) for k in ("inp", "calib", "target", "prior", "prior_cal")}
    out["hidden"] = np.zeros((B, C, NP), bool); out["chan_mask"] = np.zeros((B, C), bool)
    out["pos"] = np.zeros((B, C, 3), np.float32); out["pos_ref"] = np.zeros((B, C, 3), np.float32); out["is_bipolar"] = np.zeros((B, C), np.float32)
    for i, it in enumerate(items):
        c = it["inp"].shape[0]
        for k in ("inp", "calib", "target", "prior", "prior_cal"): out[k][i, :c] = it[k]
        out["hidden"][i, :c] = it["hidden"]; out["chan_mask"][i, :c] = True
        out["pos"][i, :c] = it["pos"]; out["pos_ref"][i, :c] = it["pos_ref"]; out["is_bipolar"][i, :c] = it["is_bipolar"]
    return out

class CachedCorpus:
    """In-memory training set built by m2_cache.py (/vol/m2cache/*.npz): datasets sampled uniformly."""
    def __init__(self, cache_dir="/vol/m2cache_v3", seed=0, data=None, p_aug=0.5, p_spec=0.0):
        import glob
        self.d = data if data is not None else load_cache(cache_dir)
        # (sessions with < 4 distinct channels are dropped once, in load_cache: the cache dict is shared by worker threads)
        self.names = sorted(self.d); self.rng = np.random.default_rng(seed); self.p_aug = p_aug; self.p_spec = p_spec
        for n in self.names:                               # sample indices per session, for calibration windows
            s = self.d[n]["sess"]; order = np.argsort(s, kind="stable"); parts = np.split(order, np.flatnonzero(np.diff(s[order])) + 1)
            self.d[n]["by_sess"] = {int(s[p[0]]): p for p in parts}
    def example(self):
        n = self.names[int(self.rng.integers(len(self.names)))]; D = self.d[n]
        i = int(self.rng.integers(len(D["sess"]))); k = int(D["sess"][i]); c = int(D["nch"][k])
        x = D["x"][i, :, :c].T.astype(np.float32)
        same = D["by_sess"][k]; same = same[same != i]
        t0 = int(self.rng.integers(0, 2000 - WIN)); tc = int(self.rng.integers(0, 2000 - CWIN))
        if len(same):
            xc = D["x"][int(self.rng.choice(same)), :, :c].T.astype(np.float32)
        else:                                         # same 10-s sample: non-overlapping 2-s target + 4-s calibration
            xc = x
            if self.rng.random() < 0.5: t0, tc = 0, WIN + int(self.rng.integers(0, 2000 - WIN - CWIN))
            else: tc, t0 = int(self.rng.integers(0, 2000 - WIN - CWIN)), 2000 - WIN
        if self.rng.random() < self.p_spec:                 # recording-filter variety (clinical band-pass etc.), same for both
            sos = spectral_filter(self.rng); x = sosfilt2(sos, x); xc = x if xc is x else sosfilt2(sos, xc)
        xt, xcw = x[:, t0:t0 + WIN], xc[:, tc:tc + CWIN]
        if self.rng.random() < self.p_aug:
            xt, xcw = session_effect(xt, xcw, D["pos"][k, :c], self.rng)
        return {"x": xt, "calib": xcw, "pos": D["pos"][k, :c].astype(np.float64),
                "pc": D["pc"][k, :c].astype(np.float64), "pos_ref": np.full((c, 3), np.nan), "dataset": n}

def spectral_filter(rng):
    """Random recording filter: high-pass 0.5-3 Hz and/or low-pass 20-40 Hz (Butterworth 2-4)."""
    from scipy.signal import butter
    hp, lp = rng.random() < 0.7, rng.random() < 0.6
    if not (hp or lp): hp = True
    o = int(rng.integers(2, 5)); f1, f2 = float(rng.uniform(0.5, 3)), float(rng.uniform(20, 40))
    if hp and lp: return butter(o, [f1, f2], btype="band", fs=FS, output="sos")
    return butter(o, f1, btype="high", fs=FS, output="sos") if hp else butter(o, f2, fs=FS, output="sos")

def sosfilt2(sos, x):
    """Zero-phase filter of a (C, T) sample, re-z-scored per channel (keeps the cache's unit-variance convention)."""
    from scipy.signal import sosfiltfilt
    y = sosfiltfilt(sos, x, axis=1); return ((y - y.mean(1, keepdims=True)) / (y.std(1, keepdims=True) + 1e-6)).astype(np.float32)

def session_effect(xt, xc, pos, rng):
    """Simulated recording-session differences, applied identically to target and calibration windows
    (same session): per-channel gain, partial re-referencing, and electrode bridging between neighbours."""
    C = xt.shape[0]
    def apply(x, g, ref, bridge):
        y = x * g[:, None]
        if ref is not None: y = y - ref[1] * (y[ref[0]] if ref[0] >= 0 else y.mean(0))[None]
        if bridge is not None:
            i, j, b = bridge; y = y.copy(); y[i] = (1 - b) * y[i] + b * y[j]
        return y.astype(np.float32)
    g = np.exp(rng.normal(0, 0.2, C))
    r = rng.random(); ref = (int(rng.integers(C)), float(rng.uniform(0.3, 1.0))) if r < 0.4 else ((-1, float(rng.uniform(0.3, 1.0))) if r < 0.6 else None)
    bridge = None
    if C > 2 and rng.random() < 0.3:
        i = int(rng.integers(C)); d = np.linalg.norm(pos - pos[i], axis=1); d[i] = np.inf
        bridge = (i, int(np.argmin(d)), float(rng.uniform(0.1, 0.5)))
    return apply(xt, g, ref, bridge), apply(xc, g, ref, bridge)

def load_cache(cache_dir="/vol/m2cache_v3", data_frac=1.0, seed=0):
    """Load the training cache. data_frac < 1 keeps that fraction of SESSIONS in every dataset (fixed seed), for the
    data-size curve; at least one session per dataset is kept."""
    import glob, os
    out = {}
    for f in sorted(glob.glob(f"{cache_dir}/*.npz")):
        z = np.load(f); d = {k: z[k] for k in z.files}
        if data_frac < 1.0:
            us = np.unique(d["sess"]); r = np.random.default_rng(seed + len(us))
            keep = r.choice(us, max(1, int(round(data_frac * len(us)))), replace=False)
            m = np.isin(d["sess"], keep); d["x"] = d["x"][m]; d["sess"] = d["sess"][m]   # pos/pc/nch are per session id
        ok = d["nch"][d["sess"]] >= 4                          # v3 cache: sessions left with < 4 distinct channels are unusable
        if not ok.all(): d["x"], d["sess"] = d["x"][ok], d["sess"][ok]
        if len(d["sess"]): out[os.path.basename(f)[:-4]] = d
    return out

"""Phase 0 pilot: can missing EEG channels be reconstructed from the others?

Data: data/raw125/sub-*.npz (30 channels, 125 Hz) from extract_raw.py.
All evaluation is leave-subjects-out (5 folds by subject).

Part A  one-shot reconstruction of k hidden channels (k = 1, 6, 16; 8 random masks each)
        nearest-electrode copy | spherical-spline interpolation | ridge (spatial) |
        ridge (spatio-temporal, +/-24 ms of context)
Part B  "any-order" models trained once with random masks (input: all channels with the
        hidden ones zeroed + a mask) used two ways:
        one-shot (fill all hidden channels at once) vs autoregressive (fill the hidden
        channel nearest to the known ones, feed it back in, repeat)
        for a linear model and a neural net (MLP)
Part C  forecasting: predict all channels h ms ahead from the last 250 ms (ridge) vs
        "persistence" (assume nothing changes)

Metric: Pearson r between reconstructed and real waveform per hidden channel,
averaged over test subjects. Runs in short chunks (time budget) and resumes.
Usage: python3 pilot.py   (re-run until it prints DONE)
"""
import glob, json, os, time, warnings
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")
T0 = time.time(); BUDGET = float(os.environ.get("BUDGET", 38))
OUT = "results/pilot_v2.json"; os.makedirs("results", exist_ok=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
save = lambda: json.dump(res, open(OUT + ".tmp", "w")) or os.replace(OUT + ".tmp", OUT)
SF, SEG = 125, 2500; LAG = 3; KS = [1, 6, 16]; NMASK = 8; NTR, NTE = 4000, 3000

# ---------------------------------------------------------------- data
files = sorted(glob.glob("data/raw125/sub-*.npz"))
EEG, GOOD, chans = [], [], None
for f in files:
    z = np.load(f); x = z["eeg"].astype(np.float64); chans = list(z["channels"])
    rel = x.std(1) / np.median(x.std(1))
    good = rel < 20                                     # drop broken channels (huge artifacts)
    x = x - x[good].mean(0, keepdims=True)              # common-average reference (good channels)
    rel = x.std(1) / np.median(x[good].std(1))
    good &= rel > 0.1                                   # drop flat channels
    mad = np.median(np.abs(x), 1, keepdims=True) * 1.4826 + 1e-9
    x = np.clip(x, -8 * mad, 8 * mad)                   # clip transient artifacts
    x = x / np.median(x[good].std(1))                   # one scale per subject keeps the spatial field intact
    EEG.append(x.astype(np.float32)); GOOD.append(good)
NS, NC = len(EEG), len(chans)
CLEAN = [s for s in range(NS) if GOOD[s].all()]
print(f"{NS} subjects, {len(CLEAN)} with all 30 channels good", flush=True)
ok = lambda subs, chs: [s for s in subs if GOOD[s][chs].all()]
import mne
mne.set_log_level("ERROR")
pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
P = np.array([pos[c] for c in chans]); D = np.linalg.norm(P[:, None] - P[None], axis=-1)
from mne.channels.interpolation import _make_interpolation_matrix

rng = np.random.default_rng(0)
def valid_idx(T, n, r):
    t = np.arange(T); t = t[(t % SEG >= LAG) & (t % SEG < SEG - LAG)]
    return np.sort(r.choice(t, size=min(n, len(t)), replace=False))
TR_IDX = [valid_idx(x.shape[1], NTR, np.random.default_rng(100 + i)) for i, x in enumerate(EEG)]
TE_IDX = [valid_idx(x.shape[1], NTE, np.random.default_rng(900 + i)) for i, x in enumerate(EEG)]
MASKS = {k: [sorted(np.random.default_rng(1000 * k + m).choice(NC, k, replace=False).tolist())
             for m in range(NMASK)] for k in KS}
_c = np.array(CLEAN)                                   # folds over clean subjects only
folds = [(_c[a].tolist(), _c[b].tolist()) for a, b in GroupKFold(5).split(_c, groups=_c)]

def stack(subs, idx_list, lag=0):
    """Rows = time points; columns = channel x lag (lag 0 only if lag=0)."""
    out = []
    for s in subs:
        x, t = EEG[s], idx_list[s]
        out.append(np.concatenate([x[:, t + l].T for l in range(-lag, lag + 1)], 1) if lag else x[:, t].T)
    return np.concatenate(out)

def corr_per_subject(Y, Yh, subs, idx_list):
    """mean over subjects of per-channel r -> array (n_channels,)"""
    rs, a = [], 0
    for s in subs:
        n = len(idx_list[s]); y, yh = Y[a:a + n], Yh[a:a + n]; a += n
        y = y - y.mean(0); yh = yh - yh.mean(0)
        rs.append((y * yh).sum(0) / np.sqrt((y ** 2).sum(0) * (yh ** 2).sum(0) + 1e-12))
    return np.mean(rs, 0)

def record(key, k, miss, obs, r):
    res.setdefault(key, [])
    for j, ch in enumerate(miss):
        res[key].append([k, chans[ch], float(D[ch, obs].min()), float(r[j])])

def out_of_time():
    return time.time() - T0 > BUDGET

# ---------------------------------------------------------------- Part A
for fi, (tr, te) in enumerate(folds):
    tag = f"A_fold{fi}"
    if res.get(tag) or out_of_time():
        continue
    for k in KS:
        for miss in MASKS[k]:
            obs = [c for c in range(NC) if c not in miss]
            trs, tes = ok(tr, list(range(NC))), ok(te, list(range(NC)))
            if not tes:
                continue
            Xtr0, Xte0 = stack(trs, TR_IDX), stack(tes, TE_IDX)
            Xtr_l, Xte_l = stack(trs, TR_IDX, LAG), stack(tes, TE_IDX, LAG)
            te_ = tes
            Yte = Xte0[:, miss]
            nn = [obs[int(np.argmin(D[m, obs]))] for m in miss]
            record("nearest", k, miss, obs, corr_per_subject(Yte, Xte0[:, nn], te_, TE_IDX))
            W = _make_interpolation_matrix(P[obs], P[miss])
            record("spline", k, miss, obs, corr_per_subject(Yte, Xte0[:, obs] @ W.T, te_, TE_IDX))
            m = Ridge(alpha=1.0).fit(Xtr0[:, obs], Xtr0[:, miss])
            record("ridge_spatial", k, miss, obs, corr_per_subject(Yte, m.predict(Xte0[:, obs]).reshape(len(Yte), -1), te_, TE_IDX))
            cols = [l * NC + c for l in range(2 * LAG + 1) for c in obs]
            m = Ridge(alpha=1.0).fit(Xtr_l[:, cols], Xtr0[:, miss])
            record("ridge_spatiotemporal", k, miss, obs, corr_per_subject(Yte, m.predict(Xte_l[:, cols]).reshape(len(Yte), -1), te_, TE_IDX))
    res[tag] = True; save(); print(tag, f"{time.time() - T0:.0f}s", flush=True)

# ---------------------------------------------------------------- Part B
def masked_input(X, hidden):
    Z = X.copy(); Mk = np.zeros_like(X); Z[:, hidden] = 0; Mk[:, hidden] = 1
    return np.concatenate([Z, Mk], 1)

def train_anyorder(Xtr, kind):
    r = np.random.default_rng(7); n = len(Xtr)
    hid = np.zeros((n, NC), bool)
    for i in range(n):
        hid[i, r.choice(NC, r.integers(1, 21), replace=False)] = True
    Z = np.where(hid, 0, Xtr); inp = np.concatenate([Z, hid.astype(np.float32)], 1)
    if kind == "linear":
        return Ridge(alpha=1.0).fit(inp, Xtr)
    return MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-4, batch_size=512, max_iter=40,
                        early_stopping=True, n_iter_no_change=5, random_state=0).fit(inp, Xtr)

for kind in ["linear", "mlp"]:
    for fi, (tr, te) in enumerate(folds):
        tag = f"B_{kind}_fold{fi}"
        if res.get(tag) or out_of_time():
            continue
        trs, te = ok(tr, list(range(NC))), ok(te, list(range(NC)))
        if not te:
            res[tag] = True; save(); continue
        Xtr0, Xte0 = stack(trs, TR_IDX), stack(te, TE_IDX)
        model = train_anyorder(Xtr0, kind)
        for k in KS:
            for miss in MASKS[k]:
                obs = [c for c in range(NC) if c not in miss]
                pred = model.predict(masked_input(Xte0, miss))
                record(f"anyorder_{kind}_oneshot", k, miss, obs, corr_per_subject(Xte0[:, miss], pred[:, miss], te, TE_IDX))
                cur = Xte0.copy(); known = list(obs); left = list(miss)
                while left:                                    # nearest-to-known first
                    c = min(left, key=lambda m: D[m, known].min())
                    pred = model.predict(masked_input(cur, left))
                    cur[:, c] = pred[:, c]; known.append(c); left.remove(c)
                record(f"anyorder_{kind}_autoregressive", k, miss, obs, corr_per_subject(Xte0[:, miss], cur[:, miss], te, TE_IDX))
        res[tag] = True; save(); print(tag, f"{time.time() - T0:.0f}s", flush=True)

# ---------------------------------------------------------------- Part C
HIST = list(range(0, 32, 2))                    # last 250 ms, every 2nd sample
HORIZONS = {"8ms": 1, "100ms": 13, "250ms": 31, "500ms": 63}
def fc_stack(subs, idx_list, h):
    Xs, Ys, P0 = [], [], []
    for s in subs:
        x = EEG[s]; t = idx_list[s]; t = t[(t % SEG >= 32) & (t % SEG < SEG - h)]
        Xs.append(np.concatenate([x[:, t - l].T for l in HIST], 1)); Ys.append(x[:, t + h].T); P0.append(x[:, t].T)
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(P0)
for fi, (tr, te) in enumerate(folds):
    tag = f"C_fold{fi}"
    if res.get(tag) or out_of_time():
        continue
    trc, tec = ok(tr, list(range(NC))), ok(te, list(range(NC)))
    if not tec:
        res[tag] = True; save(); continue
    for name, h in HORIZONS.items():
        Xa, Ya, _ = fc_stack(trc, TR_IDX, h); Xb, Yb, Pb = fc_stack(tec, TE_IDX, h)
        yh = Ridge(alpha=1.0).fit(Xa, Ya).predict(Xb)
        cc = lambda A, B: float(np.mean([np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(NC)]))
        res.setdefault("forecast", []).append([name, fi, cc(Yb, yh), cc(Yb, Pb)])
    res[tag] = True; save(); print(tag, f"{time.time() - T0:.0f}s", flush=True)

done = all(res.get(f"{p}_fold{i}") for p in ["A", "B_linear", "B_mlp", "C"] for i in range(5))
print("DONE" if done else "partial: re-run to continue")

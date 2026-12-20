"""M0: how do existing EEG foundation models compare with simple baselines at filling in
missing channels? Same subjects, masks, folds and windows for every method.

Data   data/m0/clean.npz from m0_prep.py: 36 clean FACED subjects, 30 channels, 125 Hz,
       pilot cleaning. Evaluation = 14 windows of 4.6 s per subject (even trials);
       training data for learned parts = other subjects only (leave-subjects-out, 5 folds,
       same GroupKFold split as the Phase 0 pilot). Odd trials feed the REVE readout.
Masks  k = 1, 6, 16 hidden channels, 8 masks each, same random seeds as the pilot.
Methods
  nearest      copy the nearest visible electrode
  spline       spherical-spline interpolation (Perrin et al., 1989; MNE)
  ridge        per-mask ridge from visible channels (the pilot's bar to beat), trained on
               4000 time points per training subject
  reve         REVE-base (frozen) sees all 30 channels with hidden ones set to zero; a linear
               readout maps each hidden channel's patch embedding (512) to its waveform.
               One readout per fold, trained on random masks (k = 1..16), shared by all masks.
  reve+spline  same readout, also given the spline estimate (does REVE add information?)
  (REVE runs on the first 4 of the 8 masks per k to fit the CPU budget; compare on those.)
Metric Pearson r between reconstruction and real waveform per hidden channel over a test
       subject's windows, then averaged over subjects. Also the distance to the nearest
       visible electrode, for accuracy-vs-distance.
Runs in short chunks (BUDGET seconds) and resumes; re-run until it prints DONE.
Output results/m0.json
"""
import json, os, time, warnings
import joblib
import numpy as np
from scipy.signal import resample_poly
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")
T0 = time.time(); BUDGET = float(os.environ.get("BUDGET", 36))
OUT = "results/m0.json"; CACHE = "data/m0/cache"; os.makedirs("results", exist_ok=True); os.makedirs(CACHE, exist_ok=True)
res = json.load(open(OUT)) if os.path.exists(OUT) else {"rows": [], "done": []}
def save():
    json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
late = lambda: time.time() - T0 > BUDGET
KS, NMASK = [1, 6, 16], 8
REVE_MASKS = 4                                   # CPU budget: REVE runs on the first 4 masks per k (compare on the same masks)

z = np.load("data/m0/clean.npz"); EEG = z["eeg"]; SUBS = list(z["subjects"]); CH = [str(c) for c in z["channels"]]
WS, W = z["win_starts"], int(z["win"]); NS, NC = len(EEG), len(CH)
EV, TRW = WS[0::2], WS[1::2]                                     # eval / readout-training windows
import mne
mne.set_log_level("ERROR")
pos = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
P = np.array([pos[c] for c in CH]); D = np.linalg.norm(P[:, None] - P[None], axis=-1)
from mne.channels.interpolation import _make_interpolation_matrix
MASKS = {k: [sorted(np.random.default_rng(1000 * k + m).choice(NC, k, replace=False).tolist())
             for m in range(NMASK)] for k in KS}
folds = [(a.tolist(), b.tolist()) for a, b in GroupKFold(5).split(np.arange(NS), groups=np.arange(NS))]
win = lambda s, starts: np.stack([EEG[s][:, a:a + W] for a in starts])          # (n, C, W)

def r_subject(y, yh):                       # y, yh: (n_win, W) -> r over the concatenated windows
    y = y.ravel() - y.mean(); yh = yh.ravel() - yh.mean()
    return float((y * yh).sum() / np.sqrt((y ** 2).sum() * (yh ** 2).sum() + 1e-12))

def record(method, fi, k, mi, miss, obs, preds, truth):
    """preds/truth: dict subject -> (n_win, k, W)"""
    for j, ch in enumerate(miss):
        r = np.mean([r_subject(truth[s][:, j], preds[s][:, j]) for s in truth])
        res["rows"].append([method, fi, k, mi, CH[ch], float(D[ch, obs].min()), float(r)])

# ------------------------------------------------------------------ baselines
rng = np.random.default_rng(0)
def train_points(s, n=4000):                # time points outside eval windows
    ok = np.ones(EEG[s].shape[1], bool)
    for a in EV: ok[a:a + W] = False
    return EEG[s][:, np.sort(rng.choice(np.where(ok)[0], n, replace=False))].T
for fi, (tr, te) in enumerate(folds):
    tag = f"base{fi}"
    if tag in res["done"] or late(): continue
    Xtr = np.concatenate([train_points(s) for s in tr]); test = {s: win(s, EV) for s in te}
    for k in KS:
        for mi, miss in enumerate(MASKS[k]):
            obs = [c for c in range(NC) if c not in miss]
            truth = {s: x[:, miss] for s, x in test.items()}
            nn = [obs[int(np.argmin(D[m, obs]))] for m in miss]
            record("nearest", fi, k, mi, miss, obs, {s: x[:, nn] for s, x in test.items()}, truth)
            Ws = _make_interpolation_matrix(P[obs], P[miss])
            record("spline", fi, k, mi, miss, obs, {s: np.einsum("mc,ncw->nmw", Ws, x[:, obs]) for s, x in test.items()}, truth)
            rg = Ridge(alpha=1.0).fit(Xtr[:, obs], Xtr[:, miss])
            record("ridge", fi, k, mi, miss, obs, {s: np.einsum("mc,ncw->nmw", np.atleast_2d(rg.coef_), x[:, obs]) + np.atleast_1d(rg.intercept_)[None, :, None]
                                                     for s, x in test.items()}, truth)
    res["done"].append(tag); save(); print(tag, f"{time.time() - T0:.0f}s", flush=True)

# ------------------------------------------------------------------ REVE
import torch
from transformers import AutoModel
torch.set_num_threads(4)
MD = "../../data/models"
PB = AutoModel.from_pretrained(f"{MD}/reve-positions", trust_remote_code=True)
REVE = AutoModel.from_pretrained(f"{MD}/reve-base", trust_remote_code=True).eval()
POS = PB(CH)
PATCH, STRIDE, NP = 200, 180, 5                  # 5 patches of 1 s, 0.9 s apart, cover 920 samples at 200 Hz
up = lambda x: resample_poly(x, 8, 5, axis=-1)   # 125 -> 200 Hz (575 -> 920 samples)
down = lambda x: resample_poly(x, 5, 8, axis=-1)
def embed(x, hidden):
    """x: (n, C, W) at 125 Hz; hidden: list per window of hidden channel lists.
    Returns hidden-channel patch embeddings (n, C, NP, 512) and the 200 Hz input."""
    x2 = up(x).astype(np.float32); xin = x2.copy()
    for i, h in enumerate(hidden): xin[i, h] = 0
    out = []
    with torch.no_grad():
        for a in range(0, len(xin), 32):
            b = torch.from_numpy(xin[a:a + 32]); out.append(REVE(b, POS.expand(len(b), -1, -1)).numpy())
    return np.concatenate(out), x2
def patches(x2):                                 # (..., 920) -> (..., NP, 200)
    return np.stack([x2[..., p * STRIDE:p * STRIDE + PATCH] for p in range(NP)], -2)
def unpatch(pt):                                 # (..., NP, 200) -> (..., 920), overlaps averaged
    out = np.zeros(pt.shape[:-2] + (STRIDE * (NP - 1) + PATCH,)); cnt = np.zeros(out.shape[-1])
    for p in range(NP):
        out[..., p * STRIDE:p * STRIDE + PATCH] += pt[..., p, :]; cnt[p * STRIDE:p * STRIDE + PATCH] += 1
    return out / cnt
def spline_full(x, hidden):                      # spline estimate for hidden channels, same shape as x
    out = np.zeros_like(x)
    for i, h in enumerate(hidden):
        obs = [c for c in range(NC) if c not in h]
        out[i][h] = _make_interpolation_matrix(P[obs], P[h]) @ x[i][obs]
    return out

# readout training features, computed once per subject (random masks, odd trials)
for s in range(NS):
    f = f"{CACHE}/train_{SUBS[s]}.npz"
    if os.path.exists(f) or late(): continue
    r = np.random.default_rng(500 + s); x = win(s, TRW)
    hid = [sorted(r.choice(NC, r.integers(1, 17), replace=False).tolist()) for _ in range(len(x))]
    e, x2 = embed(x, hid); sp2 = patches(up(spline_full(x, hid))); tg = patches(x2)
    E, S, Y = [], [], []
    for i, h in enumerate(hid):
        for c in h:
            E.append(e[i, c]); S.append(sp2[i, c]); Y.append(tg[i, c])
    np.savez(f, E=np.concatenate(E).astype(np.float32), S=np.concatenate(S).astype(np.float32), Y=np.concatenate(Y).astype(np.float32))
    print("train feats", SUBS[s], f"{time.time() - T0:.0f}s", flush=True)

if all(os.path.exists(f"{CACHE}/train_{s}.npz") for s in SUBS):
    for fi, (tr, te) in enumerate(folds):
        readouts = {}
        for k in KS:
            for mi, miss in enumerate(MASKS[k][:REVE_MASKS]):
                tag = f"reve{fi}_{k}_{mi}"
                if tag in res["done"] or late(): continue
                if not readouts:
                    rf = f"{CACHE}/readout_fold{fi}.joblib"
                    if os.path.exists(rf):
                        readouts = joblib.load(rf)
                    else:
                        F = [np.load(f"{CACHE}/train_{SUBS[s]}.npz") for s in tr]
                        E = np.concatenate([f["E"] for f in F]); S = np.concatenate([f["S"] for f in F]); Y = np.concatenate([f["Y"] for f in F])
                        readouts["reve"] = RidgeCV(alphas=[1, 10, 100, 1000, 1e4]).fit(E, Y)
                        readouts["reve+spline"] = RidgeCV(alphas=[1, 10, 100, 1000, 1e4]).fit(np.hstack([E, S]), Y)
                        joblib.dump(readouts, rf)
                obs = [c for c in range(NC) if c not in miss]
                preds = {m: {} for m in readouts}; truth = {}
                for s in te:
                    x = win(s, EV); e, _ = embed(x, [miss] * len(x)); sp2 = patches(up(spline_full(x, [miss] * len(x))))
                    eh = e[:, miss].reshape(-1, 512); sh = sp2[:, miss].reshape(-1, PATCH)
                    for m, feats in [("reve", eh), ("reve+spline", np.hstack([eh, sh]))]:
                        pt = readouts[m].predict(feats).reshape(len(x), len(miss), NP, PATCH)
                        preds[m][s] = down(unpatch(pt))[..., :W]
                    truth[s] = x[:, miss]
                for m in readouts: record(m, fi, k, mi, miss, obs, preds[m], truth)
                res["done"].append(tag); save(); print(tag, f"{time.time() - T0:.0f}s", flush=True)

total = 5 + 5 * len(KS) * REVE_MASKS
need = [f"base{f}" for f in range(5)] + [f"reve{f}_{k}_{m}" for f in range(5) for k in KS for m in range(REVE_MASKS)]
left = [t for t in need if t not in res["done"]]
print("DONE" if not left else f"partial {total - len(left)}/{total}: re-run to continue")

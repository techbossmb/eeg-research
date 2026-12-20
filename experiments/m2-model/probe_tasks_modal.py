"""Downstream probes (frozen features + linear classifier, tested on unseen people) on FACED and Sleep-EDF.

Tasks
  FACED (123 people, 26 common channels): emotion (9 classes), valence (positive vs negative clips),
        arousal (each person's own ratings, median split). A 10-s sample counts only if it lies inside a film clip.
  Sleep-EDF (21 people, 40 nights, Fpz-Cz + Pz-Oz bipolar): sleep stage W / N1 / N2 / N3 / REM.
Features (per 10-s sample)
  m2:<run>   frozen M2 encoder: token embeddings of each 2-s window (nothing hidden, no calibration clip),
             mean and std over tokens, averaged over the sample's five windows
  bandpower  log power per channel in delta/theta/alpha/beta/gamma (the classic baseline)
  m2:random  same architecture as the 21.5M model, untrained (does pretraining matter?)
Probe: standardised features -> logistic regression (C chosen by inner group CV); 5-fold leave-people-out;
balanced accuracy; each probe also run with "per-person feature normalisation" and with shuffled training labels.
Data cleaning = evaluation v4 (notch 50/60 Hz + 45 Hz low-pass, per-person z-score).
  modal deploy probe_tasks_modal.py ; python3 probe_tasks_modal.py run ; python3 probe_tasks_modal.py status
"""
import json, os, sys, time
import modal
APP = "eeg-m2-probe-tasks"; CODE_VERSION = "pt1"
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy", "scipy", "pandas", "mne", "scikit-learn")
         .add_local_file("m2_data.py", "/root/m2_data.py").add_local_file("m2_model.py", "/root/m2_model.py")
         .add_local_file("m2_evalcore.py", "/root/m2_evalcore.py")
         .add_local_file("results/faced_clip_labels.json", "/root/faced_clip_labels.json"))
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")
VOL = os.environ.get("VOLROOT", "/vol")
STAGES = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2", "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "REM"}

def load_task(ds):
    """-> samples (N, C, 2000) cleaned z-scored, pos, pos_ref, groups (person), labels {task: array (str, '' = unused)}"""
    import numpy as np, glob
    from m2_evalcore import filt
    files = sorted(glob.glob(f"{VOL}/external/{ds}/*.npz"))
    chsets = [list(np.load(f)["channels"]) for f in files]; common = [c for c in chsets[0] if all(c in s for s in chsets)]
    lab = json.load(open(os.environ.get("FACED_LABELS", "/root/faced_clip_labels.json"))) if ds == "faced" else None
    X, G, L = [], [], {}
    for f in files:
        z = np.load(f); cl = list(z["channels"]); ix = [cl.index(c) for c in common]
        raw = z["data"][:, :, ix].transpose(0, 2, 1).astype(np.float64)              # (n, C, 2000) µV
        x = filt(raw); mu = x.mean((0, 2), keepdims=True); sd = x.std((0, 2), keepdims=True) + 1e-6
        x = np.clip((x - mu) / sd, -10, 10).astype(np.float32)
        key = os.path.basename(f)[:-4]; n = len(x)
        if ds == "faced":
            clips = lab.get(key, []); a_med = np.median([c["arousal"] for c in clips if c["arousal"] is not None])
            emo, val, aro = [""] * n, [""] * n, [""] * n
            for i, s in enumerate(z["start_s"]):
                for c in clips:
                    if c["onset"] <= s and s + 10 <= c["onset"] + c["duration"]:
                        emo[i] = "Neutral" if c["emotion"] in ("\\\\", "\\") else c["emotion"]
                        val[i] = c["binary"] if c["binary"] in ("positive", "negative") else ""
                        aro[i] = "" if c["arousal"] is None else ("high" if c["arousal"] > a_med else "low")
            for t, v in (("emotion", emo), ("valence", val), ("arousal", aro)): L.setdefault(t, []).extend(v)
            person = key
        else:
            L.setdefault("sleep_stage", []).extend(STAGES.get(str(s), "") for s in z["stage"])
            person = key[:5]
        X.append(x); G += [person] * n
        P, R = z["pos"][ix].astype(np.float64), z["pos_ref"][ix].astype(np.float64)
    return np.concatenate(X), P, R, np.array(G), {t: np.array(v) for t, v in L.items()}, common

def bandpower(X):
    import numpy as np
    from scipy.signal import welch
    f, Pw = welch(X, fs=200, nperseg=400, axis=-1)
    bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    return np.log(np.stack([Pw[..., (f >= a) & (f < b)].mean(-1) for a, b in bands], -1) + 1e-12).reshape(len(X), -1)

def m2_features(X, P, R, ckpt=None, size="M"):
    import numpy as np, torch
    from m2_model import M2, SIZES, PATCH, NP, NPC
    from m2_data import WIN
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if ckpt:
        ck = torch.load(ckpt, map_location=dev, weights_only=False); model = M2(**SIZES[ck.get("size", "S")]); model.load_state_dict(ck["model"])
    else:
        torch.manual_seed(0); model = M2(**SIZES[size])
    model = model.to(dev).eval()
    N, C, T = X.shape; nw = T // WIN
    isb = (~np.isnan(R[:, 0])).astype(np.float32); Rz = np.nan_to_num(R, nan=0.0).astype(np.float32)
    feats = []
    for a in range(0, N, 16):
        xb = X[a:a + 16]; B = len(xb) * nw
        w = xb.reshape(len(xb), C, nw, WIN).transpose(0, 2, 1, 3).reshape(B, C, NP, PATCH)
        b = {"inp": w, "target": w, "prior": w, "calib": np.zeros((B, C, NPC, PATCH), np.float32),
             "hidden": np.zeros((B, C, NP), bool), "chan_mask": np.ones((B, C), bool),
             "pos": np.repeat(P[None].astype(np.float32), B, 0), "pos_ref": np.repeat(Rz[None], B, 0), "is_bipolar": np.repeat(isb[None], B, 0)}
        bt = {k: torch.as_tensor(v).to(dev) for k, v in b.items()}
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            h = model(bt, no_calib=True, return_hidden=True).float()            # (B, C, NP, d)
        h = h.flatten(1, 2); f = torch.cat([h.mean(1), h.std(1)], -1)          # (B, 2d)
        feats.append(f.view(len(xb), nw, -1).mean(1).cpu().numpy())
    return np.concatenate(feats)

def probe(F, y, g, seed=0):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score
    keep = y != ""; F, y, g = F[keep], y[keep], g[keep]
    out = {"n": int(len(y)), "people": int(len(set(g))), "classes": sorted(set(y.tolist())), "chance": 1.0 / len(set(y))}
    def subj_norm(Fx):
        Z = Fx.copy()
        for p in set(g): m = g == p; Z[m] = (Fx[m] - Fx[m].mean(0)) / (Fx[m].std(0) + 1e-6)
        return Z
    rng = np.random.default_rng(seed)
    for variant, FF in (("plain", F), ("person_norm", subj_norm(F))):
        for shuf in (False, True):
            accs = []
            for tr, te in GroupKFold(5).split(FF, y, g):
                ytr = y[tr].copy()
                if shuf: ytr = rng.permutation(ytr)
                sc = StandardScaler().fit(FF[tr]); A, Bm = sc.transform(FF[tr]), sc.transform(FF[te])
                best, bc = -1, 1.0
                for Cc in (0.001, 0.01, 0.1, 1.0):
                    inner = []
                    for itr, ite in GroupKFold(3).split(A, ytr, g[tr]):
                        m = LogisticRegression(C=Cc, max_iter=3000).fit(A[itr], ytr[itr]); inner.append(balanced_accuracy_score(ytr[ite], m.predict(A[ite])))
                    if np.mean(inner) > best: best, bc = np.mean(inner), Cc
                m = LogisticRegression(C=bc, max_iter=3000).fit(A, ytr); accs.append(balanced_accuracy_score(y[te], m.predict(Bm)))
            out[f"{variant}{'_shuffled' if shuf else ''}"] = {"bal_acc": float(np.mean(accs)), "folds": [round(float(x), 4) for x in accs]}
    return out

@app.function(gpu="T4", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=16384, scaledown_window=2)
def run_task(ds: str, feature: str):
    import numpy as np
    t0 = time.time(); X, P, R, G, L, chans = load_task(ds)
    if feature == "bandpower": F = bandpower(X)
    elif feature == "m2:random": F = m2_features(X, P, R, None, "M")
    else: F = m2_features(X, P, R, f"/vol/m2/{feature.split(':', 1)[1]}/ckpt.pt")
    res = {"code": CODE_VERSION, "dataset": ds, "feature": feature, "dim": int(F.shape[1]), "n_samples": int(len(X)), "channels": len(chans)}
    for t, y in L.items(): res[t] = probe(F, y, G)
    res["sec"] = round(time.time() - t0); return res

if __name__ == "__main__":
    cf, rf = "results/probe_tasks_calls.json", "results/probe_tasks.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run":
        f = modal.Function.from_name(APP, "run_task")
        feats = sys.argv[2].split(",") if len(sys.argv) > 2 else ["bandpower", "m2:lad_XS_f100", "m2:run3", "m2:lad_M_f100", "m2:random"]
        for ds in ("faced", "sleepedf"):
            for fe in feats:
                k = f"{ds}/{fe}"
                if k not in calls: calls[k] = f.spawn(ds, fe).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "status":
        res = json.load(open(rf)) if os.path.exists(rf) else {}; t0 = time.time()
        for k, cid in calls.items():
            if k in res or time.time() - t0 > 30: continue
            try: res[k] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[k] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        json.dump(res, open(rf, "w"), indent=1)
        for k, v in sorted(res.items()):
            if "error" in v: print(k, "ERROR", v["error"][:300]); continue
            for t in ("emotion", "valence", "arousal", "sleep_stage"):
                if t in v:
                    p = v[t]; print(f"{k:28s} {t:12s} n={p['n']:5d} chance {p['chance']:.3f} | plain {p['plain']['bal_acc']:.3f} (shuf {p['plain_shuffled']['bal_acc']:.3f}) | person-norm {p['person_norm']['bal_acc']:.3f} (shuf {p['person_norm_shuffled']['bal_acc']:.3f})")
        print("pending:", [k for k in calls if k not in res])

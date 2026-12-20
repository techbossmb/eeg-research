"""Score check 1 (Zyphra's tutorial files): ZUNA-added channel vs the real one, with positions as
shipped (head frame) and moved to the MRI-frame template; spherical spline on the same file as reference.
Usage: python3 zuna_tutorial_score.py <dir with sample*.fif>   (reads results/zuna_tutorial.json)"""
import json, sys, os, numpy as np, mne
from mne.channels.interpolation import _make_interpolation_matrix
mne.set_log_level("ERROR")
res = json.load(open("results/zuna_tutorial.json")); out = []
def hp(x, sf): return mne.filter.filter_data(np.asarray(x, float)[None], sf, 0.5, None)[0]
def r(a, b):
    n = min(len(a), len(b)); a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
for drop, v in res.items():
    for name, tr in v["truth"].items():
        raw = mne.io.read_raw_fif(os.path.join(sys.argv[1], name), preload=True); sf = raw.info["sfreq"]
        y = hp(tr, sf); obs = [c for c in raw.ch_names if c != drop]
        P = {c["ch_name"]: c["loc"][:3] for c in raw.info["chs"]}
        W = _make_interpolation_matrix(np.array([P[c] for c in obs]), np.array([P[drop]]))
        row = {"file": name, "drop": drop, "spline": r(y, hp((W @ raw.get_data(picks=obs))[0], sf))}
        for var in ("shipped", "mri"):
            rec = v["recon"][f"{name}|{var}"]; row[f"zuna_{var}"] = r(y, hp(rec["x"], rec["sfreq"]))
        out.append(row); print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()})
for k in ("spline", "zuna_shipped", "zuna_mri"):
    print(k, "mean r =", round(float(np.mean([o[k] for o in out])), 3))
json.dump(out, open("results/zuna_tutorial_scores.json", "w"), indent=1)

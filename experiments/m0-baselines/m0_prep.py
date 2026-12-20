"""M0 step 1: cleaned evaluation windows shared by every method.

Same cleaning as the Phase 0 pilot (pilot.py): common-average reference over good channels,
broken/flat channel detection, 8-MAD clipping, one scale per subject. Only subjects with all
30 channels good are kept (the pilot's 15 "clean" subjects).

Evaluation windows: from each of the 28 video trials (20 s each in raw125), the 4.6 s in the
middle -> 28 windows per subject. Even trials are used for evaluation, odd trials for training readouts.
Output: data/m0/clean.npz  (eeg[s]: 30 x 70000 at 125 Hz, unit scale; subjects; channels;
        win_starts: sample index of each 5-s eval window)
"""
import glob, os, numpy as np
SRC = "../phase0-channel-reconstruction/data/raw125"; OUT = "data/m0"; os.makedirs(OUT, exist_ok=True)
SEG, WIN = 2500, 575                       # 20 s trials, 4.6 s windows at 125 Hz (= 920 samples at 200 Hz = 5 REVE patches)
eeg, subs, chans = [], [], None
for f in sorted(glob.glob(f"{SRC}/sub-*.npz")):
    z = np.load(f); x = z["eeg"].astype(np.float64); chans = [str(c) for c in z["channels"]]
    rel = x.std(1) / np.median(x.std(1)); good = rel < 20
    x = x - x[good].mean(0, keepdims=True)
    rel = x.std(1) / np.median(x[good].std(1)); good &= rel > 0.1
    mad = np.median(np.abs(x), 1, keepdims=True) * 1.4826 + 1e-9
    x = np.clip(x, -8 * mad, 8 * mad); x = x / np.median(x[good].std(1))
    if good.all():
        eeg.append(x.astype(np.float32)); subs.append(os.path.basename(f)[:7])
n_tr = eeg[0].shape[1] // SEG
win_starts = np.array([t * SEG + (SEG - WIN) // 2 for t in range(n_tr)])
np.savez(f"{OUT}/clean.npz", eeg=np.stack(eeg), subjects=np.array(subs), channels=np.array(chans),
         win_starts=win_starts, sfreq=125, win=WIN)
print(len(subs), "clean subjects:", " ".join(subs)); print("channels:", " ".join(chans))

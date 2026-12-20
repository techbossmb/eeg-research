"""Phase 0, step 1: raw 30-channel EEG from the FACED BDF files (reuses the prework downloads).

Per subject: 30 scalp channels (A1/A2 dropped), 1-45 Hz band-pass, resampled to 125 Hz,
the middle 20 s of each of the 28 video-watching trials, concatenated.
Units stay microvolts (relative channel amplitudes are kept, as spatial interpolation needs them).
Output: data/raw125/sub-XXX.npz   (eeg: 30 x 70,000 float32). Resumable.
"""
import glob, os
import numpy as np, pandas as pd, mne
mne.set_log_level("ERROR")
BIDS = "../../prework/virtual-parietal/data/bids"
OUT = "data/raw125"; SF = 125.0; SEG = 20.0
os.makedirs(OUT, exist_ok=True)
for bdf in sorted(glob.glob(f"{BIDS}/sub-*/eeg/*_eeg.bdf")):
    if os.path.getsize(bdf) < 1_000_000:
        continue
    sub = os.path.basename(bdf).split("_")[0]; out = f"{OUT}/{sub}.npz"
    if os.path.exists(out):
        continue
    raw0 = mne.io.read_raw_bdf(bdf, preload=False)
    chans = [c for c in raw0.ch_names if c not in ("A1", "A2")][:30]
    parts = []
    for k in range(0, len(chans), 6):                       # small groups: low memory
        r = raw0.copy().pick(chans[k:k + 6]).load_data(); r.resample(SF); r.filter(1., 45.)
        parts.append(r.get_data()); del r
    x = np.concatenate(parts)
    if np.median(x.std(1)) < 1e-2:                          # volts -> microvolts
        x = x * 1e6
    ev = pd.read_csv(bdf.replace("_eeg.bdf", "_events.tsv"), sep="\t", encoding="utf-8-sig", na_values="n/a")
    ev = ev[ev.video_index.notna() & (ev.duration > SEG + 2)]
    segs = []
    for _, r in ev.iterrows():
        mid = (r.onset + r.duration / 2) * SF; a = int(mid - SEG * SF / 2); b = a + int(SEG * SF)
        if a >= 0 and b <= x.shape[1]:
            segs.append(x[:, a:b])
    np.savez(out + ".tmp.npz", eeg=np.concatenate(segs, 1).astype(np.float32), n_trials=len(segs),
             channels=np.array(chans), sfreq=SF)
    os.replace(out + ".tmp.npz", out); print(sub, len(segs), "trials", flush=True)

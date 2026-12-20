"""M1: held-out datasets outside the EEGDash corpus, converted to the corpus conventions.
200 Hz, 0.5-99.5 Hz band-pass, µV, 10-s samples (2000 points), no re-referencing; positions from MNE
standard_1005 in the MRI frame (same as the corpus); per-recording channel mean/std for z-scoring.
Bipolar channels carry a second position (pos_ref = the reference electrode); referential channels have pos_ref = NaN.
One .npz per recording in the Volume under /vol/external/<dataset>/.
  FACED (NEMAR nm000112): 123 people, 32 ch, 1000 Hz; 60 samples (10 min) per person spread over the recording.
  Sleep-EDF Expanded, sleep-cassette (PhysioNet): Fpz-Cz and Pz-Oz bipolar, 100 Hz (upsampled to 200);
     60 samples per night spread over the recording, with the hypnogram stage of each sample.
  modal deploy external_modal.py ; python3 external_modal.py run faced|sleepedf ; python3 external_modal.py status
"""
import json, os, sys, time
import modal
APP = "eeg-m1-external"; CODE_VERSION = "e3"
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy", "mne", "requests")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")
image_dash = modal.Image.debian_slim(python_version="3.11").pip_install("numpy", "scipy", "mne", "requests", "eegdash==0.9.1")
NS = 60

def _finish(x, sf, names, pos, pos_ref, out, extra):
    """x: (C, T) volts at sf. Filter, resample to 200 Hz, cut NS evenly spaced 10-s samples, save."""
    import numpy as np, mne
    x = mne.filter.filter_data(x.astype(np.float64), sf, 0.5, min(99.5, sf / 2 - 1), verbose="ERROR")
    if sf != 200:
        x = mne.filter.resample(x, up=200.0 / sf if sf < 200 else 1.0, down=1.0 if sf < 200 else sf / 200.0, verbose="ERROR")
    x = (x * 1e6).astype(np.float32)                                   # µV
    n_all = x.shape[1] // 2000
    starts = np.linspace(0, n_all - 1, min(NS, n_all)).round().astype(int) * 2000
    data = np.stack([x[:, a:a + 2000].T for a in starts])              # (N, 2000, C)
    stats = np.stack([x.mean(1), x.std(1)])                            # (2, C) per recording
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, data=data, channels=np.array(names), pos=np.array(pos, dtype=np.float32), pos_ref=np.array(pos_ref, dtype=np.float32),
             stats=stats.astype(np.float32), start_s=starts / 200.0, **extra)
    return {"n_samples": len(data), "n_chans": len(names), "rec_hours": x.shape[1] / 200 / 3600}

@app.function(image=image_dash, volumes={"/vol": vol}, timeout=30 * 60, cpu=2, memory=8192, scaledown_window=2)
def convert_faced(sub: str, key: str = ""):
    """FACED via the eegdash library (NEMAR's old public S3 paths return 403 since late 2026)."""
    import glob, numpy as np, mne
    from eegdash import EEGDashDataset
    tmpl = {k.lower(): v for k, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()}
    ds = EEGDashDataset(dataset="nm000112", subject=sub, cache_dir="/tmp/c")
    raw = ds.datasets[0].raw                                    # triggers the download
    raw.load_data()
    raw.pick([c for c in raw.ch_names if c.lower() in tmpl])
    names = raw.ch_names; pos = [tmpl[c.lower()] for c in names]
    info = _finish(raw.get_data(), raw.info["sfreq"], names, pos, np.full((len(names), 3), np.nan), f"/vol/external/faced/sub-{sub}.npz", {})
    vol.commit(); return {"code": CODE_VERSION, "id": sub, **info}

@app.function(volumes={"/vol": vol}, timeout=30 * 60, cpu=2, memory=8192, scaledown_window=2)
def convert_sleepedf(psg: str, hyp: str):
    import numpy as np, mne, requests
    tmpl = {k.lower(): v for k, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()}
    base = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette"
    for fn in (psg, hyp):
        r = requests.get(f"{base}/{fn}", timeout=600); r.raise_for_status(); open(f"/tmp/{fn}", "wb").write(r.content)
    raw = mne.io.read_raw_edf(f"/tmp/{psg}", preload=True, verbose="ERROR")
    pairs = {"EEG Fpz-Cz": ("Fpz", "Cz"), "EEG Pz-Oz": ("Pz", "Oz")}
    raw.pick([c for c in pairs if c in raw.ch_names]); names = raw.ch_names
    pos = [tmpl[pairs[c][0].lower()] for c in names]; pos_ref = [tmpl[pairs[c][1].lower()] for c in names]
    ann = mne.read_annotations(f"/tmp/{hyp}")
    info = _finish(raw.get_data(), raw.info["sfreq"], names, pos, pos_ref, f"/vol/external/sleepedf/{psg[:-8]}.npz", {})
    # sleep stage at the middle of each saved sample
    z = np.load(f"/vol/external/sleepedf/{psg[:-8]}.npz"); mids = z["start_s"] + 5.0
    stage = []
    for t in mids:
        hit = [d for o, du, d in zip(ann.onset, ann.duration, ann.description) if o <= t < o + du]
        stage.append(hit[0] if hit else "unknown")
    np.savez(f"/vol/external/sleepedf/{psg[:-8]}.npz", **{k: z[k] for k in z.files}, stage=np.array(stage))
    vol.commit(); return {"code": CODE_VERSION, "id": psg, **info, "stages": sorted(set(stage))}

@app.function(timeout=300, scaledown_window=2)
def probe(urls: list):
    import requests
    out = {}
    for u in urls:
        try:
            r = requests.get(u, timeout=30, stream=True); out[u] = [r.status_code, r.headers.get("content-length"), r.text[:600] if r.status_code != 200 or "xml" in r.headers.get("content-type", "") else ""]
        except Exception as e: out[u] = [str(e)[:200]]
    return out

@app.function(timeout=120, scaledown_window=2)
def list_sleepedf():
    import requests
    import re
    html = requests.get("https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/", timeout=60).text
    return sorted(set(re.findall(r'href="(SC[0-9A-Z]+-(?:PSG|Hypnogram)\.edf)"', html)))

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cf, rf = "results/external_calls.json", "results/external.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run" and sys.argv[2] == "faced":
        f = modal.Function.from_name(APP, "convert_faced")
        only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
        for line in open("faced_annex_keys.tsv"):
            if only and line.split()[0] not in only: continue
            sub, key = line.split()
            if f"faced/{sub}" not in calls: calls[f"faced/{sub}"] = f.spawn(sub, key).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "run" and sys.argv[2] == "sleepedf":
        recs = modal.Function.from_name(APP, "list_sleepedf").remote()
        psgs = sorted(r for r in recs if r.endswith("-PSG.edf"))
        hyps = {h[:6]: h for h in recs if h.endswith("-Hypnogram.edf")}
        f = modal.Function.from_name(APP, "convert_sleepedf")
        for p in psgs[:40]:                                            # first 40 nights (~20 people)
            if f"sleepedf/{p}" not in calls and p[:6] in hyps: calls[f"sleepedf/{p}"] = f.spawn(p, hyps[p[:6]]).object_id
        json.dump(calls, open(cf, "w"), indent=1); print(len(calls), "jobs")
    elif sys.argv[1] == "status":
        res = json.load(open(rf)) if os.path.exists(rf) else {}; t0 = time.time()
        for d, cid in calls.items():
            if d in res or time.time() - t0 > 30: continue
            try: res[d] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError: pass
            except Exception as e: res[d] = {"id": d, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        json.dump(res, open(rf, "w"))
        ok = [v for v in res.values() if "n_samples" in v]
        for ds in ("faced", "sleepedf"):
            k = [d for d in calls if d.startswith(ds)]; o = [res[d] for d in k if d in res and "n_samples" in res[d]]
            e = [res[d] for d in k if d in res and "error" in res[d]]
            print(f"{ds}: {len(o)}/{len(k)} done, {len(e)} errors, {sum(x['n_samples'] for x in o) * 10 / 3600:.1f} h saved")
            for x in e[:3]: print("   ERR", x["id"], x["error"][:200])

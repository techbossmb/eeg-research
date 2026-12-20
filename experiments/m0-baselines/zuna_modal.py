"""M0, ZUNA 1.1 on a Modal GPU (run by Claude; no notebook clicking).

Same 36 subjects, evaluation windows and masks as m0_run.py (data/m0/zuna_eval_windows.npz,
built from data/m0/clean.npz). One Modal call per mask, all in parallel; each call writes one
.fif per subject, runs zuna.reconstruct_fif with the masked channels marked for repair
(50 diffusion steps, the package default). The hidden channels are REMOVED from the input file
and ZUNA is asked to add them at their scalp positions (target_channel_count=[names]).
Why: in "repair" mode (repair_channels=...) ZUNA still uses the bad channel's own data. Validation on
F8 / 9 subjects: repair mode r=0.985 with the real data present, 0.22 with that data replaced by noise
(results/m0_zuna_validation_*.json), so repair mode leaks and is not a reconstruction test. Scores exactly like m0_run.py: per hidden channel,
Pearson r over a subject's 14 windows (first 4.6 s of each), averaged over subjects.
Also returns an alignment check (r on one visible channel; should be high).

  modal deploy zuna_modal.py                     # build image (weights baked in) + deploy
  python3 zuna_modal.py spawn                    # start all 12 masks, saves call ids
  python3 zuna_modal.py collect                  # gather finished results -> results/m0_zuna.json
No Modal Volumes are used (they bill storage); data travels inside the image.
"""
import json, os, sys
import modal

APP, GPU, TIMEOUT = "eeg-m0-zuna", "L4", 40 * 60          # hard cap per call
CHUNK = 9                                                 # subjects per call (~75 s each + ~5 min setup)
DATA = "data/m0/zuna_eval_windows.npz"

def _download_weights():
    from huggingface_hub import hf_hub_download
    for f in ["config.json", "model-00001-of-00001.safetensors", "model.safetensors.index.json"]:
        hf_hub_download("Zyphra/ZUNA1.1", f)

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("zuna==1.1.6")
         .run_function(_download_weights)
         .add_local_file(DATA, "/data/zuna_eval_windows.npz"))
app = modal.App(APP, image=image)

@app.function(gpu=GPU, timeout=TIMEOUT)
def run_chunk(k: int, m: int, cs: list, subs_idx: list, mode: str = "drop", pos: str = "mri"):
    import time, numpy as np, mne
    mne.set_log_level("ERROR")
    import zuna
    import zuna.visualization.reconstruction_overlay as ov
    ov.plot_reconstruction_overlay = lambda *a, **kw: None          # skip plots
    t0 = time.time()
    z = np.load("/data/zuna_eval_windows.npz")
    EEG, SUBS, CH = z["eeg"], [str(s) for s in z["subjects"]], [str(c) for c in z["channels"]]
    SF, W5, WL, NW = int(z["sfreq"]), int(z["win"]), int(z["eval_len"]), int(z["n_win"])
    EEG = EEG[subs_idx]; SUBS = [SUBS[i] for i in subs_idx]
    fif = "/tmp/fif"; os.makedirs(fif, exist_ok=True)
    info = mne.create_info(CH, SF, "eeg")
    rng = np.random.default_rng(0)
    keep = [c for c in range(len(CH)) if c not in cs]
    # Electrode positions. ZUNA adds missing channels using the standard_1005 template in MNE's MRI
    # frame (and expects positions within +/-0.12 m). raw.set_montage("standard_1020") instead puts the
    # file's channels in MNE's head frame, ~5 cm away (F8 off by 4.8 cm). pos="mri" gives every channel
    # its template position in the same MRI frame ZUNA uses for the added ones.
    tmpl = {kk.lower(): v for kk, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()}
    def set_pos(r):
        if pos == "mri":
            r.set_montage(mne.channels.make_dig_montage(ch_pos={n: tmpl[n.lower()] for n in r.ch_names}, coord_frame="head"))
        else:
            r.set_montage("standard_1020")
    for s, x in zip(SUBS, EEG):
        x = x.astype(np.float64).copy()
        if mode == "drop":                          # hidden channels are absent from the input; ZUNA adds them by position
            r = mne.io.RawArray(x[keep] * 10e-6, mne.create_info([CH[c] for c in keep], SF, "eeg"))
        else:                                       # "noise": channel present but its data replaced (leakage check)
            x[cs] = rng.standard_normal((len(cs), x.shape[1])) * x[cs].std(1, keepdims=True)
            r = mne.io.RawArray(x * 10e-6, info)
        set_pos(r)
        r.save(f"{fif}/{s}_raw.fif", overwrite=True)
    out = "/tmp/out"
    if mode == "drop":
        zuna.reconstruct_fif(fif, out, "/tmp/fig", tmp_dir="/tmp/ztmp", gpu_device=0,
                             target_channel_count=[CH[c] for c in cs], sample_steps=50)
    else:
        zuna.reconstruct_fif(fif, out, "/tmp/fig", tmp_dir="/tmp/ztmp", gpu_device=0,
                             repair_channels=[CH[c] for c in cs], sample_steps=50)
    t_model = time.time() - t0
    def rsub(y, yh):
        y = y.ravel() - y.mean(); yh = yh.ravel() - yh.mean()
        return float((y * yh).sum() / np.sqrt((y ** 2).sum() * (yh ** 2).sum() + 1e-12))
    def windows(a):
        a = a[:NW * W5]; a = np.pad(a, (0, NW * W5 - len(a))); return a.reshape(NW, W5)[:, :WL]
    obs = [c for c in range(len(CH)) if c not in cs]
    per = {c: [] for c in cs}; check = []; meta = {}
    for si, s in enumerate(SUBS):
        r = mne.io.read_raw_fif(f"{out}/full_reconstruction/{s}_raw.fif", preload=True)
        meta = {"out_sfreq": r.info["sfreq"], "out_n_times": r.n_times}
        if r.info["sfreq"] != SF: r.resample(SF)
        names = [n.lower() for n in r.ch_names]; X = r.get_data()
        for c in cs:
            per[c].append(rsub(windows(EEG[si, c]), windows(X[names.index(CH[c].lower())])))
        check.append(rsub(windows(EEG[si, obs[0]]), windows(X[names.index(CH[obs[0]].lower())])))
    return {"k": k, "mask": m, "mode": mode, "pos": pos, "subjects": SUBS, "rows": [["zuna1.1", k, m, CH[c], float(np.mean(per[c])), [float(v) for v in per[c]]] for c in cs],
            "check_visible": float(np.mean(check)), "seconds_model": round(t_model), "seconds_total": round(time.time() - t0),
            "gpu": GPU, **meta}

def _masks():
    import numpy as np
    z = np.load(DATA)
    return [(int(k), int(m), [int(c) for c in cs.split(",")]) for k, m, cs in (s.split("|") for s in z["masks"])]

if __name__ == "__main__":
    ids_file, out_file = "results/m0_zuna_calls.json", "results/m0_zuna.json"
    cmd = sys.argv[1]
    if cmd == "spawn":
        f = modal.Function.from_name(APP, "run_chunk")
        which = [int(i) for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(12)
        ids = json.load(open(ids_file)) if os.path.exists(ids_file) else {}
        for i, (k, m, cs) in enumerate(_masks()):
            if i not in which: continue
            for a in range(0, 36, CHUNK):
                key = f"{k}_{m}_s{a}"
                if key not in ids:
                    ids[key] = f.spawn(k, m, cs, list(range(a, min(a + CHUNK, 36)))).object_id
        json.dump(ids, open(ids_file, "w"), indent=1); print(len(ids), "calls:", ids)
    elif cmd == "collect":
        ids = json.load(open(ids_file)); res = json.load(open(out_file)) if os.path.exists(out_file) else {}
        for key, cid in ids.items():
            if key in res: continue
            try:
                res[key] = modal.FunctionCall.from_id(cid).get(timeout=0)
            except TimeoutError:
                print(key, "running")
            except Exception as e:
                res[key] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}; print(key, "ERROR", res[key]["error"][:200])
        json.dump(res, open(out_file, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        done = {k: v for k, v in res.items() if "rows" in v}
        print(f"{len(done)}/{len(ids)} done")
        for k, v in sorted(done.items()):
            print(k, "r=%.3f" % (sum(r[4] for r in v["rows"]) / len(v["rows"])), "check=%.3f" % v["check_visible"], f"{v['seconds_total']}s", v.get("out_sfreq"))
        # combine chunks: per (k, mask, channel) the mean over all 36 subjects' r
        import collections
        per = collections.defaultdict(list); nsub = collections.Counter()
        for key, v in done.items():
            for _, k, m, ch, _, rs in v["rows"]:
                per[(k, m, ch)] += rs
        full = [["zuna1.1", k, m, ch, sum(rs) / len(rs), len(rs)] for (k, m, ch), rs in per.items()]
        json.dump({"rows": full, "note": "method, k, mask, channel, mean r over subjects, n subjects"}, open("results/m0_zuna_combined.json", "w"), indent=1)
        for kk in (1, 6, 16):
            v = [r[4] for r in full if r[1] == kk]
            if v: print(f"ZUNA {kk} hidden: r={sum(v)/len(v):.3f} over {len(v)} channel-cases, subjects per case {min(r[5] for r in full if r[1]==kk)}-{max(r[5] for r in full if r[1]==kk)}")


@app.function(gpu=GPU, timeout=30 * 60)
def tutorial_check(blobs: dict, drop: str):
    """Check 1: Zyphra's own tutorial .fif files. Remove channel `drop`, ask ZUNA to add it back
    (target_channel_count=[drop]); once with the files' positions as shipped (head frame) and once with
    every channel moved to the standard_1005 MRI-frame template that ZUNA uses for added channels.
    Returns the original and reconstructed `drop` signals (256 Hz) for scoring outside."""
    import numpy as np, mne
    mne.set_log_level("ERROR")
    import zuna
    import zuna.visualization.reconstruction_overlay as ov
    ov.plot_reconstruction_overlay = lambda *a, **kw: None
    tmpl = {kk.lower(): v for kk, v in mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"].items()}
    os.makedirs("/tmp/tin", exist_ok=True); fin = "/tmp/tin"
    truth = {}
    for name, b in blobs.items():
        open(f"/tmp/{name}", "wb").write(b)
        raw = mne.io.read_raw_fif(f"/tmp/{name}", preload=True)
        if drop not in raw.ch_names: continue
        truth[name] = raw.get_data(picks=[drop])[0].tolist()
        for variant in ("shipped", "mri"):
            r = raw.copy().drop_channels([drop])
            if variant == "mri":
                r.set_montage(mne.channels.make_dig_montage(ch_pos={n: tmpl[n.lower()] for n in r.ch_names}, coord_frame="head"))
            r.save(f"{fin}/{name[:-4]}_{variant}_raw.fif", overwrite=True)
    zuna.reconstruct_fif(fin, "/tmp/tout", "/tmp/tfig", tmp_dir="/tmp/ttmp", gpu_device=0,
                         target_channel_count=[drop], sample_steps=50)
    out = {}
    for name in truth:
        for variant in ("shipped", "mri"):
            r = mne.io.read_raw_fif(f"/tmp/tout/full_reconstruction/{name[:-4]}_{variant}_raw.fif", preload=True)
            out[f"{name}|{variant}"] = {"sfreq": r.info["sfreq"], "x": r.get_data(picks=[drop])[0].tolist()}
    return {"drop": drop, "truth": truth, "recon": out}

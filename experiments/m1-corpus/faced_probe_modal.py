"""Find FACED's current download location via the eegdash library (NEMAR's old S3 paths now return 403)."""
import modal
app = modal.App("eeg-faced-probe", image=modal.Image.debian_slim(python_version="3.11").pip_install("eegdash"))

@app.function(timeout=900, scaledown_window=2)
def probe():
    import inspect, os, glob, traceback
    out = {}
    try:
        import eegdash
        out["version"] = getattr(eegdash, "__version__", "?")
        from eegdash import EEGDashDataset
        out["sig"] = str(inspect.signature(EEGDashDataset.__init__))[:600]
        try:
            ds = EEGDashDataset(dataset="nm000112", subject="000", cache_dir="/tmp/c")
            out["n"] = len(ds.datasets) if hasattr(ds, "datasets") else str(ds)[:200]
            try:
                r = ds.datasets[0].raw; out["raw"] = [r.info["sfreq"], len(r.ch_names), r.n_times]
            except Exception as e: out["raw_err"] = traceback.format_exc()[-800:]
        except Exception as e: out["ds_err"] = traceback.format_exc()[-1200:]
        out["files"] = [(f, os.path.getsize(f)) for f in glob.glob("/tmp/c/**/*", recursive=True) if os.path.isfile(f)][:10]
    except Exception as e:
        out["err"] = traceback.format_exc()[-800:]
    return out

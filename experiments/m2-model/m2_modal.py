"""M2 training on Modal (L4 GPU). Checkpoints and logs go to the Volume under /vol/m2/<run>/ (resumable).
  modal deploy m2_modal.py
  python3 m2_modal.py data_check            # CPU: build a few batches, time them
  python3 m2_modal.py train <run> <steps>   # spawn a GPU training run (hard timeout below)
  python3 m2_modal.py log <run>             # print the training log
"""
import json, os, sys, time
import modal

APP = "eeg-m2"; CODE_VERSION = "m2-v5-ladder"
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.5.1", "numpy", "scipy", "pandas", "pyarrow", "zarr>=3.1", "mne")
         .add_local_file("m2_data.py", "/root/m2_data.py").add_local_file("m2_model.py", "/root/m2_model.py"))
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")

def batches(seed, batch, p_forecast=0.3, p_drop_calib=0.2, data=None, p_aug=0.5, p_spec=0.0):
    import numpy as np, m2_data as D
    corp = D.CachedCorpus(seed=seed, data=data, p_aug=p_aug, p_spec=p_spec) if data is not None else D.Corpus(split="train", seed=seed)
    rng = np.random.default_rng(seed + 1)
    while True:
        items = []
        while len(items) < batch:
            ex = corp.example()
            if ex is not None: items.append(D.to_tokens(ex, rng, p_forecast))
        b = D.collate(items, maxc=D.MAXC)
        b["drop_calib"] = rng.random((batch, 1)) < p_drop_calib
        b["n_spatial"] = sum(it["mode"] == "spatial" for it in items)
        yield b

@app.function(volumes={"/vol": vol}, timeout=20 * 60, cpu=4, memory=32768, scaledown_window=2)
def data_check(n=4, batch=64, cache_dir="/vol/m2cache_v3", data_frac=1.0):
    import m2_data as D
    vol.reload(); t0 = time.time(); cache = D.load_cache(cache_dir, data_frac); t_load = time.time() - t0
    t0 = time.time(); g = batches(0, batch, data=cache); out = [{"load_sec": round(t_load, 1), "datasets": len(cache),
          "samples": int(sum(len(v["sess"]) for v in cache.values())), "gb": round(sum(v["x"].nbytes for v in cache.values()) / 1e9, 1)}]
    for i in range(n):
        t = time.time(); b = next(g)
        out.append({"sec": round(time.time() - t, 2), "shapes": {k: list(v.shape) for k, v in b.items() if hasattr(v, "shape")},
                    "hidden_frac": float(b["hidden"].mean()), "n_spatial": int(b["n_spatial"]),
                    "inp_std": float(b["inp"][b["chan_mask"]].std()), "nan": int(sum(int((v != v).sum()) for k, v in b.items() if hasattr(v, "dtype") and v.dtype.kind == "f"))})
    return {"code": CODE_VERSION, "total_sec": round(time.time() - t0, 1), "batches": out}

@app.function(gpu="L4", volumes={"/vol": vol}, timeout=10 * 60 * 60, cpu=8, memory=32768, scaledown_window=2)
def train(run: str, steps: int, batch: int = 64, lr: float = 3e-4, workers: int = 7,
          cache_dir: str = "/vol/m2cache_v3", data_frac: float = 1.0, p_aug: float = 0.5, p_spec: float = 0.3, size: str = "S"):
    import torch, numpy as np, threading, queue
    from m2_model import M2, loss_fn, SIZES
    torch.backends.cuda.matmul.allow_tf32 = True
    d = f"/vol/m2/{run}"; os.makedirs(d, exist_ok=True)
    dev = "cuda"; model = M2(**SIZES[size]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    step, log = 0, []
    if os.path.exists(f"{d}/ckpt.pt"):
        ck = torch.load(f"{d}/ckpt.pt", map_location=dev); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]; log = json.load(open(f"{d}/log.json"))
    n_params = sum(p.numel() for p in model.parameters())
    # background data threads (CPU-bound numpy/zarr; GIL released in I/O and BLAS)
    import m2_data as D
    vol.reload(); cache = D.load_cache(cache_dir, data_frac)   # whole training cache in RAM, shared by threads
    q = queue.Queue(maxsize=32)
    def worker(seed):
        for b in batches(seed, batch, data=cache, p_aug=p_aug, p_spec=p_spec): q.put(b)
    for w in range(workers): threading.Thread(target=worker, args=(1000 * step + w,), daemon=True).start()
    sched = lambda s: lr * min(1.0, (s + 1) / 500) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps)))
    t0 = time.time(); acc = {"nll": 0.0, "mse": 0.0, "n": 0}
    while step < steps:
        bn = q.get()
        b = {k: torch.as_tensor(v, device=dev) for k, v in bn.items() if hasattr(v, "shape")}
        for g_ in opt.param_groups: g_["lr"] = sched(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mean, logvar = model(b)
        nll, mse = loss_fn(mean.float(), logvar.float(), b)
        opt.zero_grad(set_to_none=True); nll.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        acc["nll"] += nll.item(); acc["mse"] += mse.item(); acc["n"] += 1; step += 1
        if step % 100 == 0 or step == steps:
            log.append({"step": step, "nll": acc["nll"] / acc["n"], "mse": acc["mse"] / acc["n"], "lr": sched(step),
                        "sec": round(time.time() - t0, 1), "queue": q.qsize()}); acc = {"nll": 0.0, "mse": 0.0, "n": 0}
            json.dump(log, open(f"{d}/log.json", "w"))
        if step % 2000 == 0 or step == steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "code": CODE_VERSION, "size": size}, f"{d}/ckpt.pt")
            vol.commit()
    vol.commit()
    json.dump({"cache_dir": cache_dir, "data_frac": data_frac, "p_aug": p_aug, "p_spec": p_spec, "size": size, "batch": batch, "lr": lr,
               "samples": int(sum(len(v["sess"]) for v in cache.values()))}, open(f"{d}/config.json", "w")); vol.commit()
    return {"code": CODE_VERSION, "run": run, "steps": step, "params": n_params, "sec": round(time.time() - t0), "last": log[-3:]}

@app.function(volumes={"/vol": vol}, timeout=120, scaledown_window=2)
def read_log(run: str):
    vol.reload(); p = f"/vol/m2/{run}/log.json"
    return json.load(open(p)) if os.path.exists(p) else []

if __name__ == "__main__":
    cmd = sys.argv[1]; cf = "results/m2_calls.json"
    calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if cmd == "data_check":
        c = modal.Function.from_name(APP, "data_check").spawn(); calls["data_check"] = c.object_id; print(c.object_id)
    elif cmd == "train":
        run, steps = sys.argv[2], int(sys.argv[3])
        kw = dict(a.split("=") for a in sys.argv[4:]); kw = {k: (float(v) if k in ("data_frac", "p_aug", "p_spec", "lr") else v) for k, v in kw.items()}
        c = modal.Function.from_name(APP, "train").spawn(run, steps, **kw); calls[f"train/{run}"] = c.object_id; print(c.object_id)
    elif cmd == "get":
        try: print(json.dumps(modal.FunctionCall.from_id(calls[sys.argv[2]]).get(timeout=0), indent=1, default=str)[:3000])
        except TimeoutError: print("running")
    elif cmd == "log":
        for r in modal.Function.from_name(APP, "read_log").remote(sys.argv[2])[-int(sys.argv[3]) if len(sys.argv) > 3 else -15:]: print(r)
    json.dump(calls, open(cf, "w"), indent=1)

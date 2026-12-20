"""M2 training on any machine (no Modal): same recipe as m2_modal.train, plain PyTorch.

  python3 m2_train.py --run lad_M_f100 --steps 30000 --size M --cache_dir /data/m2cache_v3 --out_dir /data/runs

Resumable: checkpoints <out_dir>/<run>/ckpt.pt every --ckpt_every steps, on --max_minutes, and on SIGTERM/SIGINT;
re-running the same command continues from the last checkpoint. Writes log.json (every 100 steps), config.json and,
when finished, done.json. --mem_frac caps this process's share of GPU memory (shared machines).
"""
import argparse, json, os, signal, sys, threading, queue, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m2_data as D
from m2_model import M2, loss_fn, SIZES

CODE_VERSION = "m2-train-local-3"   # 2: independent init per encoder layer; grad-norm logging. 3: calib_prior / cov_bias options

def batches(seed, batch, data, p_forecast=0.3, p_drop_calib=0.2, p_aug=0.5, p_spec=0.3):
    corp = D.CachedCorpus(seed=seed, data=data, p_aug=p_aug, p_spec=p_spec)
    rng = np.random.default_rng(seed + 1)
    while True:
        items = []
        while len(items) < batch:
            ex = corp.example()
            if ex is not None: items.append(D.to_tokens(ex, rng, p_forecast))
        b = D.collate(items, maxc=D.MAXC)
        b["drop_calib"] = rng.random((batch, 1)) < p_drop_calib
        yield b

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--size", default="S", choices=sorted(SIZES)); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation (effective batch = batch * accum)")
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--cache_dir", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_frac", type=float, default=1.0); ap.add_argument("--p_aug", type=float, default=0.5)
    ap.add_argument("--p_spec", type=float, default=0.3); ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop + checkpoint after this long (0 = no limit)")
    ap.add_argument("--mem_frac", type=float, default=0, help="cap on this process's GPU memory share (0 = none)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--calib_prior", type=int, default=0); ap.add_argument("--cov_bias", type=int, default=0)
    ap.add_argument("--p_drop_calib", type=float, default=0.2)
    a = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    d = os.path.join(a.out_dir, a.run); os.makedirs(d, exist_ok=True)
    if os.path.exists(f"{d}/done.json"): print("already done:", open(f"{d}/done.json").read()); return
    torch.manual_seed(a.seed)
    model_kw = {"calib_prior": bool(a.calib_prior), "cov_bias": bool(a.cov_bias)}
    model = M2(**SIZES[a.size], **model_kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    step, log = 0, []
    if os.path.exists(f"{d}/ckpt.pt"):
        ck = torch.load(f"{d}/ckpt.pt", map_location=dev, weights_only=False)  # our own checkpoint
        assert ck.get("size", "S") == a.size, "checkpoint size differs from --size"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        log = json.load(open(f"{d}/log.json")) if os.path.exists(f"{d}/log.json") else []
        print(f"resuming {a.run} at step {step}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.time(); cache = D.load_cache(a.cache_dir, a.data_frac, seed=a.seed)
    n_samples = int(sum(len(v["sess"]) for v in cache.values()))
    cfg = {k: v for k, v in vars(a).items()}; cfg.update(code=CODE_VERSION, params=n_params, samples=n_samples,
                                                          device=dev, load_sec=round(time.time() - t0, 1))
    json.dump(cfg, open(f"{d}/config.json", "w"), indent=1)
    print(f"{a.run}: {n_params/1e6:.2f}M params, {n_samples} samples ({n_samples*10/3600:.0f} h), device {dev}, "
          f"cache load {cfg['load_sec']} s", flush=True)

    q = queue.Queue(maxsize=32)
    def worker(seed):
        for b in batches(seed, a.batch, cache, p_aug=a.p_aug, p_spec=a.p_spec, p_drop_calib=a.p_drop_calib): q.put(b)
    for w in range(a.workers):
        threading.Thread(target=worker, args=(1000 * step + 100 * a.seed + w,), daemon=True).start()

    sched = lambda s: float(a.lr * min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / a.steps))))
    stop = {"flag": False}
    def on_signal(sig, frm): stop["flag"] = True
    signal.signal(signal.SIGTERM, on_signal); signal.signal(signal.SIGINT, on_signal)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "code": CODE_VERSION,
                    "size": a.size, "model_kw": model_kw}, f"{d}/ckpt.tmp"); os.replace(f"{d}/ckpt.tmp", f"{d}/ckpt.pt")
        json.dump(log, open(f"{d}/log.json", "w"))

    t_start = time.time(); acc = {"nll": 0.0, "mse": 0.0, "n": 0, "gn": 0.0}
    use_amp = dev == "cuda"
    while step < a.steps:
        for g_ in opt.param_groups: g_["lr"] = sched(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            bn = q.get()
            b = {k: torch.as_tensor(v, device=dev) for k, v in bn.items() if hasattr(v, "shape")}
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_amp):
                mean, logvar = model(b)
            nll, mse = loss_fn(mean.float(), logvar.float(), b)
            (nll / a.accum).backward()
            acc["nll"] += nll.item() / a.accum; acc["mse"] += mse.item() / a.accum
        acc["gn"] += float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)); opt.step()
        acc["n"] += 1; step += 1
        if step % 100 == 0 or step == a.steps:
            log.append({"step": step, "nll": acc["nll"] / acc["n"], "mse": acc["mse"] / acc["n"], "lr": sched(step), "grad_norm": acc["gn"] / acc["n"],
                        "sec": round(time.time() - t_start, 1), "queue": q.qsize()}); acc = {"nll": 0.0, "mse": 0.0, "n": 0, "gn": 0.0}
            json.dump(log, open(f"{d}/log.json", "w"))
            print(json.dumps(log[-1]), flush=True)
        if step % a.ckpt_every == 0 or step == a.steps: save()
        if stop["flag"] or (a.max_minutes and time.time() - t_start > 60 * a.max_minutes):
            save(); print(f"stopped at step {step} (resumable)", flush=True); sys.exit(3)   # 3 = stopped early, not finished
    save()
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    json.dump({"run": a.run, "steps": step, "params": n_params, "last": log[-3:], "code": CODE_VERSION, "device": dev,
               "gpu_name": torch.cuda.get_device_name(0) if dev == "cuda" else None, "peak_gpu_gb": peak,
               "sec_per_step": round(log[-1]["sec"] / max(1, len(log) and log[-1]["step"]), 4) if log else None},
              open(f"{d}/done.json", "w"), indent=1)
    print("done", a.run, step, flush=True)

if __name__ == "__main__":
    main()

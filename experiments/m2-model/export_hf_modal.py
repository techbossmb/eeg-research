"""Copy the M2 training cache and the frozen evaluation sets from the Modal Volume to a PRIVATE Hugging Face
dataset repo, so a GPU machine elsewhere can download them (eeg-runner `fetch_data` job). Also uploads the
run3 (6.5M) and lad_M_f100 (21.5M) checkpoints, to check that evaluation on the new machine reproduces the Modal scores.

  python3 m2_eval.py export                       # first: freeze eval sets to /vol/evalsets
  modal deploy export_hf_modal.py
  python3 export_hf_modal.py run <hf-repo-name>   # e.g. eeg-m2-data -> <your-hf-user>/eeg-m2-data (private)
  python3 export_hf_modal.py status

Uses the Modal Secret "huggingface-write" (HF_TOKEN with write access; the "huggingface" secret is read-only). The repo is created private if it does not exist.
"""
import json, os, sys
import modal
APP = "eeg-export-hf"
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub>=0.25", "hf_transfer")
app = modal.App(APP, image=image)
vol = modal.Volume.from_name("eeg-corpus")

@app.function(volumes={"/vol": vol}, secrets=[modal.Secret.from_name("huggingface-write")], timeout=3 * 60 * 60,
              cpu=4, memory=8192, scaledown_window=2)
def push(repo_name: str):
    import time
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=tok); user = api.whoami()["name"]; repo = f"{user}/{repo_name}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    vol.reload(); out = {"repo": repo, "private": True}
    import shutil
    for run in ("run3", "lad_M_f100"):                      # checkpoints for the cross-platform check (same scores as Modal?)
        os.makedirs(f"/tmp/ckpt/{run}", exist_ok=True); shutil.copy(f"/vol/m2/{run}/ckpt.pt", f"/tmp/ckpt/{run}/ckpt.pt")
    for src, dst in (("/vol/evalsets", "evalsets"), ("/tmp/ckpt/run3", "ckpt_run3"), ("/tmp/ckpt/lad_M_f100", "ckpt_lad_M_f100"),
                     ("/vol/m2cache_v3", "m2cache_v3")):
        t = time.time()
        files = sorted(os.listdir(src)); size = sum(os.path.getsize(f"{src}/{f}") for f in files)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=src, path_in_repo=dst, commit_message=f"add {dst}")
        out[dst] = {"files": len(files), "gb": round(size / 1e9, 2), "minutes": round((time.time() - t) / 60, 1)}
    return out

if __name__ == "__main__":
    cf = "results/export_hf_calls.json"; calls = json.load(open(cf)) if os.path.exists(cf) else {}
    if sys.argv[1] == "run":
        calls["push"] = modal.Function.from_name(APP, "push").spawn(sys.argv[2]).object_id; json.dump(calls, open(cf, "w")); print(calls["push"])
    elif sys.argv[1] == "status":
        try: print(json.dumps(modal.FunctionCall.from_id(calls["push"]).get(timeout=0), indent=1))
        except TimeoutError: print("running")

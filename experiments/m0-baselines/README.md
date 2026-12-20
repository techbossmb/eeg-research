# M0: existing EEG foundation models vs simple baselines (channel reconstruction)

Question: do large pretrained EEG models fill in missing channels better than simple methods?

- `m0_prep.py`: 36 clean FACED subjects (pilot cleaning), 28 windows of 4.6 s each → `data/m0/clean.npz`
- `m0_run.py`: nearest, spherical spline, per-mask ridge, REVE-base (+ linear readout), REVE + spline. 5-fold leave-subjects-out, k = 1/6/16 hidden channels. Resumable; re-run until DONE.
- `m0_summary.py` → `results/m0_summary.json`

Model weights live in `data/models/` (not in git). ZUNA 1.1 needs a GPU (out of memory on a 4 GB CPU sandbox); not yet run.

## Results (Pearson r with the real waveform, first 4 masks per k, 36 subjects)

| Method | 1 hidden | 6 hidden | 16 hidden |
|---|---|---|---|
| Nearest electrode | 0.78 | 0.75 | 0.72 |
| Spherical spline | 0.88 | 0.86 | 0.82 |
| Per-mask ridge | **0.94** | **0.91** | **0.88** |
| REVE (frozen) + linear readout | 0.46 | 0.53 | 0.52 |
| REVE + spline readout | 0.86 | 0.85 | 0.82 |

Caveat: REVE's released weights are an encoder only. Hidden channels were given to it as zeros, which it was not trained on, and the readout is linear. So this tests whether its frozen embeddings carry the hidden channel's waveform, not REVE's best possible reconstruction.

## ZUNA 1.1 (Modal L4 GPU; `zuna_modal.py`, `zuna_tutorial_score.py`)

ZUNA could not run in the 4 GB CPU sandbox, so it runs on Modal. Validation before any full run:

| Setup (hidden channel F8, 9 subjects) | r |
|---|---|
| "Repair" mode, real F8 data left in the file | 0.985 (**leak**: repair mode still uses the channel's own data) |
| "Repair" mode, F8 data replaced by noise | 0.22 |
| F8 removed, ZUNA adds it (`target_channel_count`), positions via `set_montage` (head frame) | −0.13 |
| Same, all positions moved to the standard_1005 MRI-frame template ZUNA uses for added channels | **0.35** |
| Spline / per-mask ridge on F8 | 0.81 / 0.945 |

Coordinate-frame bug: `raw.set_montage()` gives MNE head-frame positions, while ZUNA places added channels from the template in the MRI frame, ~5 cm away (F8: 4.8 cm). Zyphra's own tutorial files have the same mismatch.

Check on Zyphra's own tutorial data (tutorials/data/1_fif_input, 4 files, 12–16 ch, 15 s; drop C3 or C4, ZUNA adds it back): spline r = 0.75, ZUNA 0.30 (positions as shipped) / 0.32 (MRI frame).

Caveat: ZUNA is generative, so one diffusion sample is a plausible draw, not a best estimate; correlation with the true signal penalises that. Averaging several samples may score higher (not tested yet).

## Conclusion (M0 done, 2026-12-08)

| Method (36 subjects unless noted; r at 1 / 6 / 16 hidden) | 1 | 6 | 16 |
|---|---|---|---|
| **Per-mask ridge** (trained on other subjects, same dataset) | **0.94** | **0.91** | **0.88** |
| MLP, any mask (Phase 0 pilot) | 0.92 | 0.90 | 0.86 |
| Spherical spline (no training) | 0.88 | 0.86 | 0.82 |
| REVE + spline readout | 0.86 | 0.85 | 0.82 |
| REVE (frozen) + linear readout | 0.46 | 0.53 | 0.52 |
| ZUNA 1.1, fair add-channel mode (F8, 9 subjects) | 0.35 | – | – |

- Neither off-the-shelf foundation model beats spherical spline at reconstructing missing channels on held-out people; ZUNA also loses to spline on Zyphra's own tutorial data (0.31 vs 0.75).
- A little in-domain data matters most: per-mask ridge is the bar, not spline. Caveat: ridge and the MLP train on the same dataset (same headset/lab); spline, REVE and ZUNA do not.
- Benchmarking pitfalls found in ZUNA: "repair" mode leaks the channel's own data (0.985 → 0.22 when it is replaced by noise); added channels are placed in a different coordinate frame than `set_montage` positions (~5 cm off), including in Zyphra's tutorial files.
- Not tested: averaging several ZUNA diffusion samples; ZUNA full 36-subject run (skipped: ~$10 to confirm a result seen on two datasets).
- Implication for our model: the claim to test is cross-dataset — trained on many datasets, beat spline out of the box on a new headset/dataset and beat per-dataset ridge after a little adaptation.

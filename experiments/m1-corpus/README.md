# M1: multi-dataset corpus (slice v0) and per-dataset baselines

Source: EEGDash Corpus v0 (Hugging Face `EEGDash/eegdash-corpus-v0`; Shahi, Aristimunha, Delorme, arXiv 2611.06356): 77 datasets, 14,014 h, Zarr, 10-s samples at 200 Hz, 0.5-99.5 Hz, µV, electrode positions in metres. A reproduction of REVE's pretraining data.

- `corpus_modal.py` (Modal app `eeg-m1-corpus`, Volume `eeg-corpus`): `inspect`, `pull` (per-dataset slice), `verify`, `build_index` (quality flags + training index).
- `baselines_modal.py` (app `eeg-m1-baselines`): per-dataset reconstruction baselines.
- The Hugging Face token is a Modal Secret (`huggingface`) set by the project owner.

## Slice v0
- Up to 5 h per dataset, shard files spread over each dataset's buckets → **506 h** (462 h train, 44 h held out), 182,183 samples. PEERS (ds004395) came in at 154 h (one shard minimum per each of its 434 buckets); the training loader must cap per-dataset sampling weights.
- **Held-out datasets** (M4 new dataset/device test): ds004706, nm000181, ds002721, ds005262, nm000244, ds005505 (HBN R1, same device as other HBN releases), ds003004, nm000250. Plus FACED and Sleep-EDF (not in the corpus).

## Corpus checks
- **Positions:** standard-named electrodes match MNE `standard_1005` in the MRI frame exactly (0.0 cm). Consistent across the corpus; same frame as ZUNA. Only ds002680 (0.131 m) and ds003690 (0.126 m) exceed ±0.12 m.
- **Unit errors in 9/77 datasets** (median channel std outside 2-500 µV): ds003775, ds004408, ds004840, ds005262 (10^5-10^10 too large), nm000123, ds003825, nm000215, nm000245 (~10^3 too large), nm000181 (0.17 µV, too small). Harmless for training because inputs are z-scored per session/channel from the stored stats.
- **Bad channel-sessions** (flat < 5% or > 20x the session median std): 1.2% hours-weighted; worst ds005511 (HBN R7) 22.5%.

## Per-dataset baselines (Pearson r, leave-subjects-out, 5 folds; hidden 1 / ~20% / ~50% of channels, 4 masks each)
Mean over 75 datasets, spline / ridge: 1 hidden 0.826 / 0.843; ~20% 0.827 / 0.841; ~50% 0.793 / 0.828.

**The bar depends on the montage density** (~20% hidden):

| Channels | Datasets | Spline | Ridge | Ridge wins |
|---|---|---|---|---|
| < 24 | 7 | 0.61 | 0.72 | 6/7 |
| 24-69 | 52 | 0.84 | 0.85 | 43/52 |
| ≥ 70 | 16 | 0.88 | 0.86 | 1/16 |

Sparse caps: learning from other people helps a lot. Dense caps: neighbours are close, interpolation is already strong, and ridge has few subjects per dataset to learn from. ds003004 skipped (every subject has a different montage); PEERS (ds004395) still running at time of writing.

| Dataset | Ch | Subj | Spline / ridge, 1 hidden | ~20% | ~50% |
|---|---|---|---|---|---|
| ds004840 | 8 | 9 | 0.63 / 0.71 | 0.65 / 0.72 | 0.55 / 0.63 |
| ds005262 | 8 | 12 | 0.17 / 0.60 | 0.17 / 0.56 | 0.36 / 0.48 |
| nm000123 | 8 | 12 | 0.83 / 0.87 | 0.79 / 0.87 | 0.69 / 0.84 |
| nm000138 | 16 | 8 | 0.59 / 0.52 | 0.65 / 0.52 | 0.64 / 0.61 |
| nm000244 | 16 | 40 | 0.55 / 0.71 | 0.66 / 0.73 | 0.58 / 0.72 |
| ds002721 | 19 | 21 | 0.84 / 0.88 | 0.81 / 0.88 | 0.72 / 0.82 |
| nm000181 | 21 | 27 | 0.49 / 0.72 | 0.56 / 0.76 | 0.51 / 0.72 |
| nm000250 | 27 | 14 | 0.60 / 0.48 | 0.71 / 0.62 | 0.66 / 0.63 |
| ds004324 | 28 | 16 | 0.77 / 0.82 | 0.71 / 0.74 | 0.64 / 0.76 |
| nm000158 | 29 | 31 | 0.80 / 0.83 | 0.77 / 0.81 | 0.70 / 0.79 |
| nm000385 | 29 | 5 | 0.58 / 0.59 | 0.58 / 0.60 | 0.52 / 0.58 |
| nm000267 | 30 | 16 | 0.95 / 0.95 | 0.92 / 0.93 | 0.89 / 0.92 |
| ds002680 | 31 | 13 | 0.84 / 0.86 | 0.86 / 0.89 | 0.77 / 0.84 |
| ds004147 | 31 | 12 | 0.75 / 0.80 | 0.77 / 0.81 | 0.72 / 0.81 |
| ds004152 | 31 | 19 | 0.79 / 0.85 | 0.82 / 0.87 | 0.73 / 0.86 |
| ds004262 | 31 | 21 | 0.80 / 0.87 | 0.83 / 0.88 | 0.77 / 0.85 |
| ds004264 | 31 | 20 | 0.77 / 0.83 | 0.80 / 0.85 | 0.73 / 0.84 |
| nm000266 | 31 | 13 | 0.97 / 0.98 | 0.94 / 0.96 | 0.91 / 0.94 |
| ds002778 | 32 | 31 | 0.85 / 0.88 | 0.80 / 0.84 | 0.72 / 0.80 |
| ds004356 | 32 | 15 | 0.89 / 0.90 | 0.85 / 0.91 | 0.87 / 0.91 |
| nm000215 | 32 | 36 | 0.79 / 0.69 | 0.80 / 0.77 | 0.73 / 0.75 |
| nm000216 | 32 | 29 | 0.58 / 0.61 | 0.60 / 0.65 | 0.48 / 0.66 |
| nm000217 | 32 | 21 | 0.70 / 0.63 | 0.69 / 0.65 | 0.57 / 0.64 |
| ds005586 | 51 | 13 | 0.93 / 0.92 | 0.84 / 0.86 | 0.84 / 0.86 |
| ds004572 | 58 | 21 | 0.94 / 0.94 | 0.89 / 0.90 | 0.85 / 0.87 |
| ds005121 | 58 | 10 | 0.95 / 0.94 | 0.92 / 0.92 | 0.90 / 0.92 |
| ds004315 | 59 | 16 | 0.79 / 0.79 | 0.82 / 0.83 | 0.78 / 0.81 |
| ds004582 | 59 | 25 | 0.85 / 0.89 | 0.90 / 0.91 | 0.87 / 0.89 |
| ds004603 | 60 | 13 | 0.89 / 0.89 | 0.81 / 0.84 | 0.80 / 0.83 |
| nm000146 | 60 | 9 | 0.98 / 0.98 | 0.96 / 0.96 | 0.96 / 0.96 |
| ds003690 | 61 | 19 | 0.87 / 0.92 | 0.90 / 0.91 | 0.87 / 0.89 |
| ds003846 | 61 | 10 | 0.86 / 0.84 | 0.82 / 0.82 | 0.81 / 0.83 |
| ds004148 | 61 | 14 | 0.93 / 0.93 | 0.92 / 0.93 | 0.91 / 0.93 |
| ds004561 | 61 | 20 | 0.85 / 0.84 | 0.86 / 0.87 | 0.80 / 0.83 |
| ds004902 | 61 | 31 | 0.79 / 0.85 | 0.78 / 0.85 | 0.76 / 0.83 |
| ds005189 | 61 | 17 | 0.95 / 0.95 | 0.93 / 0.94 | 0.90 / 0.92 |
| ds005273 | 61 | 19 | 0.85 / 0.88 | 0.82 / 0.87 | 0.82 / 0.86 |
| ds005620 | 61 | 16 | 0.87 / 0.83 | 0.89 / 0.88 | 0.89 / 0.88 |
| nm000173 | 61 | 13 | 0.87 / 0.89 | 0.85 / 0.81 | 0.83 / 0.80 |
| ds003825 | 62 | 9 | 0.82 / 0.90 | 0.80 / 0.88 | 0.74 / 0.87 |
| ds004279 | 62 | 21 | 0.88 / 0.92 | 0.91 / 0.93 | 0.88 / 0.91 |
| ds004951 | 62 | 10 | 0.80 / 0.77 | 0.78 / 0.77 | 0.77 / 0.76 |
| ds005697 | 62 | 14 | 0.88 / 0.92 | 0.89 / 0.90 | 0.85 / 0.87 |
| nm000273 | 62 | 18 | 0.96 / 0.96 | 0.96 / 0.97 | 0.95 / 0.96 |
| nm000323 | 62 | 16 | 0.96 / 0.96 | 0.96 / 0.96 | 0.94 / 0.95 |
| nm000338 | 62 | 15 | 0.96 / 0.96 | 0.96 / 0.96 | 0.95 / 0.95 |
| ds003969 | 63 | 19 | 0.88 / 0.89 | 0.83 / 0.84 | 0.80 / 0.83 |
| ds004043 | 63 | 15 | 0.90 / 0.90 | 0.86 / 0.87 | 0.83 / 0.86 |
| ds004477 | 63 | 9 | 0.85 / 0.86 | 0.84 / 0.84 | 0.81 / 0.82 |
| ds004816 | 63 | 17 | 0.93 / 0.94 | 0.88 / 0.89 | 0.85 / 0.88 |
| ds004817 | 63 | 17 | 0.86 / 0.82 | 0.83 / 0.83 | 0.79 / 0.82 |
| ds005089 | 63 | 14 | 0.89 / 0.88 | 0.86 / 0.87 | 0.81 / 0.85 |
| ds005095 | 63 | 24 | 0.93 / 0.94 | 0.91 / 0.91 | 0.87 / 0.89 |
| ds005594 | 63 | 14 | 0.91 / 0.93 | 0.86 / 0.86 | 0.82 / 0.84 |
| nm000232 | 63 | 9 | 0.93 / 0.92 | 0.91 / 0.91 | 0.87 / 0.89 |
| ds001787 | 64 | 15 | 0.69 / 0.78 | 0.76 / 0.83 | 0.72 / 0.82 |
| ds003775 | 64 | 62 | 0.83 / 0.84 | 0.78 / 0.80 | 0.72 / 0.77 |
| nm000238 | 64 | 14 | 0.90 / 0.91 | 0.85 / 0.87 | 0.83 / 0.85 |
| nm000245 | 64 | 23 | 0.84 / 0.74 | 0.79 / 0.75 | 0.76 / 0.75 |
| ds005505 | 115 | 11 | 0.75 / 0.69 | 0.84 / 0.80 | 0.82 / 0.80 |
| ds005508 | 117 | 15 | 0.79 / 0.82 | 0.88 / 0.87 | 0.86 / 0.84 |
| ds005510 | 117 | 13 | 0.76 / 0.85 | 0.88 / 0.85 | 0.86 / 0.84 |
| ds005511 | 117 | 12 | 0.71 / 0.77 | 0.87 / 0.83 | 0.85 / 0.83 |
| ds005512 | 119 | 12 | 0.89 / 0.86 | 0.88 / 0.85 | 0.87 / 0.84 |
| ds005507 | 120 | 13 | 0.83 / 0.77 | 0.82 / 0.79 | 0.80 / 0.78 |
| ds004408 | 121 | 14 | 0.90 / 0.90 | 0.91 / 0.91 | 0.90 / 0.90 |
| ds003887 | 122 | 14 | 0.91 / 0.90 | 0.92 / 0.91 | 0.90 / 0.90 |
| ds003885 | 123 | 12 | 0.90 / 0.89 | 0.92 / 0.91 | 0.91 / 0.91 |
| ds004357 | 123 | 9 | 0.86 / 0.86 | 0.87 / 0.87 | 0.86 / 0.86 |
| ds005506 | 123 | 11 | 0.87 / 0.84 | 0.86 / 0.83 | 0.84 / 0.83 |
| ds005514 | 123 | 13 | 0.90 / 0.86 | 0.89 / 0.87 | 0.87 / 0.86 |
| ds005509 | 124 | 14 | 0.92 / 0.90 | 0.90 / 0.88 | 0.88 / 0.87 |
| ds004706 | 127 | 17 | 0.87 / 0.90 | 0.88 / 0.87 | 0.87 / 0.87 |
| nm000172 | 127 | 14 | 0.94 / 0.97 | 0.92 / 0.94 | 0.92 / 0.94 |
| ds004284 | 128 | 17 | 0.88 / 0.83 | 0.84 / 0.79 | 0.82 / 0.77 |

## Update 2026-12-09: corpus v1, tuned baselines, significance

**Corpus v1:** up to 12 h per dataset (PEERS 154 h) → 984 h indexed (892 h train, 92 h held out). Modal billing report shows no Volume storage charge (1 TiB/month allowance); total Modal spend so far $4.31.

**Baselines v4** (`baselines_modal.py`): adds `ridge_cv` (alpha by efficient leave-one-out CV over samples) and `ridge_spline` (spline + CV-ridge on the spline residual, i.e. ridge shrunk toward spline), and per-subject scores. **Significance** (`significance.py` → `results/significance.json`): per dataset, paired per-subject differences with 95% bootstrap CIs; across datasets, Wilcoxon signed-rank. 75 datasets (PEERS pending, ds003004 skipped).

Mean r (spline / tuned ridge):

| Channels (n datasets) | 1 hidden | ~20% hidden | ~50% hidden |
|---|---|---|---|
| < 24 (8) | 0.63 / **0.74** (p = 0.02) | 0.63 / **0.72** (p = 0.11) | 0.59 / **0.69** (p = 0.02) |
| 24–69 (51) | 0.86 / **0.87** (p = 5e-4) | 0.84 / **0.86** (p = 2e-6) | 0.80 / **0.85** (p = 1e-9) |
| ≥ 70 (16) | **0.87** / 0.86 (p = 0.09) | **0.88** / 0.87 (p = 0.09) | 0.86 / 0.86 (p = 0.03, ridge +0.003) |

- Sparse and medium caps: ridge beats spline, consistently and significantly (except ~20% sparse: n = 8, p = 0.11). The gain grows with the number of hidden channels.
- Dense caps: essentially a tie; spline slightly ahead with few hidden channels (not significant at 0.05).
- Tuning alpha: significant but negligible (+0.001–0.002 r). Untuned ridge was not the reason it lost on dense caps.
- Ridge shrunk toward spline: no gain over tuned ridge. Caveat: alpha was chosen by leave-one-sample-out CV within training subjects, which cannot see person-to-person shift; leave-subject-out CV is the fairer test of the prior.
- Reading: with enough samples, ridge already learns the best linear map for the training people; on dense caps that map transfers to new people slightly worse than the generic smooth spline → between-person variability is the limiting factor, which is what in-context adaptation targets.

## Design experiments for M2 (2026-12-09; `design_modal.py` d2, `design_analysis.py` → `results/design_summary.json`)
76 datasets, ~20% of channels hidden, 2 masks, 5 folds by subject; up to 40 people × 20 ten-second samples per dataset. Means across datasets; p = Wilcoxon across datasets.

| Experiment | Result | Meaning for M2 |
|---|---|---|
| **E1 adaptation gap** (first ~25% of a person's samples as calibration) | cross-person 0.857 → same-person 0.897 / adapted 0.898; **+0.040 r, 75/76 datasets, p = 4e-13**, same size at every montage density (≈27% less unexplained variance) | Adapting to the person is worth more than any other change we tried: build a calibration context into M2 from the start. Caveat: calibration and test come from the same session; cross-session adaptation not yet tested. |
| **E2 physics prior, alpha by leave-subject-out CV** | ridge_spline_loso 0.865 vs ridge_cv 0.854 (+0.011, 72/76, p = 1e-13) and vs spline 0.838 (+0.026, 72/76); **beats spline even on dense caps** (+0.005, 15/17, p = 0.003). LOSO picks alpha 1e3–1e4 (sample-CV picked ~100) | New bar for every density: spline + strongly regularised learned correction. Tuning must be done across people, not samples. Supports building in the physics. |
| **E3 time context** (ridge with ±25 / ±50 ms lags) | slightly worse (−0.004, p = 0.004) | Channel reconstruction is instantaneous for linear models; temporal context only matters for forecasting or non-linear structure. |
| **E4 forecasting** (all channels, 240 ms history) | 10 ms: ridge 0.73 vs no-change 0.60; 100 ms: 0.54 vs 0.54 (tie); 250 ms: 0.26 vs 0.20; on dense caps no-change wins at 100–250 ms | Linear forecasting is weak beyond ~10 ms. Forecasting is where a non-linear model has the most room, and the hardest claim. |
| **E6 normalisation** | per-channel z-score beats one scale per session: spline −0.021, ridge −0.031 r with the per-session scale (p < 1e-8) | Normalise per channel (per session). |

## Cross-session adaptation (`crosssession_modal.py`, results/xsession_summary.json)
32 datasets where people have 2+ sessions in the slice. Test = later 75% of one session; calibration = first 25% of the same session, or the same amount from another session of the same person.

| Calibration | r (mean of 32 datasets) |
|---|---|
| none (other people only) | 0.864 |
| same session | **0.902** |
| different session | 0.850 (adapted) / 0.845 (within) |

Same-session minus other-session: +0.052, 31/32 datasets, p = 9e-10; other-session adapted vs none: −0.014 (p = 0.11). **The adaptation gain is session-specific** (electrode placement, contact, reference, state that day), not a stable property of the person → calibrate at the start of each session; model setup effects explicitly. Caveat: "session" means days in some datasets and runs in others.

## Held-out external datasets (`external_modal.py`, `ext_baselines_modal.py`)
Converted to corpus conventions (200 Hz, 0.5-99.5 Hz, µV, 10-s samples, MRI-frame positions; bipolar channels get `pos_ref`) under `/vol/external/` on the Modal Volume.
- **FACED** (123 people, 60 samples each = 20.5 h; via `eegdash` 0.9.1 because NEMAR's public S3 paths now return 403). 26 channels common to all files (T3/T4/T5/T6/A1/A2 not in every file). Hidden 1 / 6 / 16, r: nearest 0.73/0.71/0.70; spline 0.79/0.81/0.72; tuned ridge 0.83/0.85/0.82; ridge+spline (LOSO) = tuned ridge; adapted (same session) 0.87/0.88/0.84 vs 0.83/0.85/0.82 on the same test portion. Lower than M0 (ridge 0.94/0.91/0.88) because M0 used common-average reference, artifact clipping, 125 Hz and only the 36 cleanest people; here the corpus conventions apply (no re-referencing, all 123 people).
- **Sleep-EDF** (sleep-cassette, 40 nights, 21 people, 6.7 h; Fpz-Cz and Pz-Oz bipolar; hypnogram stage per sample). Predicting one channel from the other: r ≈ 0.06 for ridge, copy and adapted → a near-zero linear bar (stress test).

## M1 summary
984 h corpus (77 datasets) + FACED + Sleep-EDF held out; per-dataset baselines with significance. New bar: spline + leave-person-out-regularised ridge correction (best on every montage density). Same-session calibration: +0.04 r everywhere; cross-session: none. Time lags don't help reconstruction; linear forecasting fades beyond ~10 ms; per-channel normalisation. Modal spend for M0+M1: $6.58.

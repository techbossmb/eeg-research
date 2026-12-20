# M2: first model (run1)

**Model** (`m2_model.py`): transformer, 6.45M parameters (d=256, 8 layers). Tokens = (channel, 0.25-s patch) for a 2-s target window and a 2-s calibration window from the same session; each token carries Fourier features of the electrode's 3D position (plus the reference electrode for bipolar channels). Hidden cells start from a physics prior (spherical spline for hidden channels, persistence for forecasting); the head predicts a correction and a log-variance (Gaussian NLL). Zero-initialised head, so training starts exactly at the prior.

**Training** (`m2_data.py`, `m2_cache.py`, `m2_modal.py`): cache of 279 h from 69 training datasets (≤1,500 ten-second samples each, 32 channels per session, per-channel z-score). 30,000 steps, batch 64, AdamW 3e-4 cosine, one L4 GPU, 84 min, $2.02. Masks: 70% hide 1..C/2 channels, 30% hide the last 0.25/0.5/1 s; calibration dropped 20% of the time. Hidden-cell MSE 0.70 → ~0.35.

**Evaluation** (`m2_eval.py`): 10 held-out sources never seen in training: 8 held-out corpus datasets, FACED, Sleep-EDF. ≤20 people × 6 samples, ≤32 channels, ~20% of channels hidden (2 masks). Baselines on identical windows: spline (prior) and the M1 bar, spline + ridge correction trained on the *other people of the same dataset* (alpha by leave-person-out CV). M2 is zero-shot on these datasets.

**Mains hum.** The corpus is not notch-filtered: 50/60 Hz hum is 22–98% of signal power in some datasets (ds005262 98.5%, nm000244 63%, ds005505 40%, ds004706 22%). Hum is predictable and inflated raw scores (e.g. ds005262 forecast 0.93), so the table uses scores after a 40 Hz low-pass (applied to truth and predictions alike).

## Results (Pearson r, < 40 Hz)

| Dataset | Ch | Hum | Spline | Bar: spline + ridge (in-dataset) | **M2 + calibration (zero-shot)** | M2 − bar | ±1σ / ±2σ coverage | Forecast 0–0.25 s: persistence / M2 |
|---|---|---|---|---|---|---|---|---|
| nm000250 | 27 | 2% | 0.870 | 0.876 | **0.931** | +0.055 | 0.78 / 0.96 | 0.33 / 0.42 |
| nm000244 | 16 | 63% | 0.611 | 0.689 | **0.727** | +0.038 | 0.69 / 0.92 | 0.35 / 0.76 |
| ds005505 (HBN R1) | 32 of 129 | 40% | 0.732 | 0.766 | **0.797** | +0.031 | 0.80 / 0.97 | 0.40 / 0.66 |
| ds004706 | 32 of 128 | 22% | 0.884 | 0.904 | 0.905 | +0.001 | 0.80 / 0.97 | 0.36 / 0.49 |
| ds002721 | 19 | 4% | 0.901 | 0.936 | 0.934 | −0.002 | 0.72 / 0.95 | 0.36 / 0.49 |
| ds005262 | 8 | 98% | 0.536 | 0.617 | 0.608 | −0.009 | 0.49 / 0.82 | 0.03 / 0.75 |
| FACED | 26 | 5% | 0.843 | 0.883 | 0.870 | −0.013 | 0.69 / 0.95 | 0.38 / 0.50 |
| nm000181 (NMT, clinical) | 21 | 0% | 0.554 | **0.739** | 0.592 | −0.147 | 0.60 / 0.88 | 0.04 / 0.17 |
| Sleep-EDF (2 bipolar) | 2 | 1% | 0.000 | 0.075 | 0.028 | −0.047 | 0.27 / 0.48 | 0.38 / 0.51 |

ds003004 skipped (every person has a different montage).

**Reading**
- Zero-shot M2 beats spline on every dataset (mean +0.05 r) and matches or beats the in-dataset-trained bar on 6 of 9 — without ever seeing these datasets or people.
- It fails on NMT (clinical): spline is poor there (0.55) and in-dataset ridge learns dataset-specific structure (0.74) that M2 can't infer zero-shot, and calibration doesn't recover it. A "new setup" case to target in M3.
- The calibration window adds little (mixed, ±0.03); the linear adaptation in M1 gained +0.04. The model is not yet exploiting it.
- Uncertainty is well calibrated on in-distribution data (≈68–80% within 1σ, 92–97% within 2σ) and overconfident exactly where M2 is out of its depth (NMT, ds005262, Sleep-EDF).
- Forecasting the next 0.25 s beats persistence by about +0.1 r on clean datasets; higher numbers on hum-heavy datasets are not trustworthy.

**Next fixes:** notch-filter (50/60 Hz + harmonics) the training cache and eval; make calibration matter (longer/more calibration context, train with session-specific perturbations); in-eval ridge forecast baseline; data-size curve.

## Run 2 (2026-12-10)
Changes from run 1:
- **Hum:** cache v2 and eval v3 use a 4th-order 45 Hz low-pass (zero-phase), then a per-session z-score.
- **Calibration:** the calibration window is 4 s.
- **Session effects:** 50% of training examples get simulated session effects (channel gain, partial re-reference, electrode bridging). The same effect is applied to the target and the calibration window.
- **Forecast baseline:** ridge AR (next 0.25 s from the previous 0.5 s, per channel, pooled, leave-person-out alpha).
- **Data-size runs:** each of the three runs had 30k steps at batch 64.

Spatial test (~20% of channels hidden), Pearson r. The bar is spline + an in-dataset ridge correction with leave-person-out alpha. M2 is zero-shot on these datasets.

| Dataset | raw hum share | spline | bar | M2 no calib | M2 + 4-s calib | M2 50% data | M2 25% data | ±1σ / ±2σ coverage |
|---|---|---|---|---|---|---|---|---|
| nm000250 | 0.01 | 0.940 | 0.933 | 0.951 | **0.954** | 0.954 | 0.955 | 0.73 / 0.95 |
| nm000244 | 0.92 | 0.673 | 0.726 | 0.736 | **0.749** | 0.743 | 0.755 | 0.68 / 0.92 |
| ds005505 | 0.22 | 0.801 | **0.840** | 0.805 | 0.815 | 0.814 | 0.815 | 0.78 / 0.96 |
| ds004706 | 0.35 | 0.884 | 0.909 | 0.912 | **0.916** | 0.916 | 0.915 | 0.74 / 0.96 |
| ds002721 | 0.03 | 0.888 | 0.933 | 0.934 | **0.936** | 0.936 | 0.937 | 0.67 / 0.93 |
| ds005262 | 0.99 | 0.762 | **0.844** | 0.819 | 0.835 | 0.827 | 0.842 | 0.51 / 0.77 |
| FACED | 0.05 | 0.829 | 0.878 | 0.871 | 0.878 | 0.876 | 0.878 | 0.68 / 0.94 |
| nm000181 (NMT) | 0.00 | 0.561 | **0.739** | 0.623 | 0.628 | 0.622 | 0.619 | 0.59 / 0.87 |
| Sleep-EDF | 0.02 | 0.000 | **0.073** | -0.004 | 0.016 | 0.015 | 0.051 | 0.41 / 0.67 |

Forecast of the last 0.25 s, all channels visible, r:

| Dataset | persistence | ridge AR | M2 |
|---|---|---|---|
| nm000250 | 0.373 | **0.494** | 0.468 |
| nm000244 | 0.480 | **0.806** | 0.798 |
| ds005505 | 0.514 | 0.538 | **0.590** |
| ds004706 | 0.416 | 0.485 | **0.516** |
| ds002721 | 0.380 | 0.451 | **0.522** |
| ds005262 | 0.141 | **0.923** | 0.880 |
| FACED | 0.401 | 0.481 | **0.521** |
| NMT | 0.041 | **0.423** | 0.193 |
| Sleep-EDF | 0.387 | 0.447 | **0.512** |

Reading:
- **Spatial:** zero-shot M2 beats the in-dataset bar on 4 datasets, ties on 1 (FACED) and loses on 4: ds005505, ds005262, NMT and Sleep-EDF. NMT is the large gap (−0.11).
- **Calibration:** the calibration window now helps on all 9 datasets, but only by about +0.009 r (run 1 was mixed). That is still well below the +0.04 that a same-session ridge correction gained in M1.
- **Data size:** the curve is flat. 25% of the data (~70 h) does as well as 100% (279 h) for this 6.5M-parameter model at 30k steps. Data is not the bottleneck at this scale; model size, steps or objective may be.
- **Forecasting:** M2 beats ridge AR on 5 of 9 datasets (+0.04 to +0.07). It loses on NMT (big) and on the two datasets with the most hum.
- **Hum is not fully removed:** a 4th-order 45 Hz low-pass attenuates 50 Hz by only ~10 dB after filtfilt. On ds005262 (99% hum) and nm000244 (92%), residual hum still dominates and inflates the forecast scores. A notch filter, or a steeper filter, is needed in both the cache and the eval.
- **Uncertainty:** coverage is well calibrated in-distribution. It is overconfident on ds005262, NMT and Sleep-EDF.

## After run 2: hum fix and NMT analysis (2026-12-10)
Code: `probe_modal.py` (diagnostics), `m2_eval.py` ev4, `m2_cache3.py` (cache v3), results in `results/probe.json` and `results/eval.json` (keys `@v4`, `@v4car`, `@v4bp`, `@v4bpcar`).

### 1. Mains hum
The run-2 filter (Butterworth-4 low-pass at 45 Hz) left most of the hum in place. Median hum share of power on held-out data:

| Dataset | raw | run-2 filter | notch 50/60 + Butterworth-8 45 Hz (v4) |
|---|---|---|---|
| ds005262 | 0.995 | **0.981** | 0.0005 |
| nm000244 | 0.929 | **0.403** | 0.0001 |
| ds005505 | 0.233 | 0.0004 | 0.0000 |

- Run-2 scores on ds005262 and nm000244 were mostly hum. Re-scored with v4 cleaning (same run-2 model):
  - ds005262: bar 0.844 → 0.721; M2 0.835 → **0.631** (now loses by 0.09; this dataset has only 8 channels).
  - nm000244: bar 0.726 → 0.701; M2 0.749 → 0.713 (still wins).
  - Forecast on ds005262: ridge AR 0.92 → 0.73; M2 0.88 → **0.45**.
  - The other datasets are unchanged (±0.01).
- The training cache had little residual hum (≤0.7% after the run-2 filter). Cache v3 (`m2_cache3.py`, from v2) applies the v4 cleaning anyway.

### 2. Duplicate channels
- NMT stores A1 and A2 as the same signal (r = 1.0). The ridge bar "reconstructed" a hidden A1 from A2 perfectly.
- Dropping exact duplicates (|r| > 0.999) lowers the NMT bar from 0.739 to **0.689**; M2 scores 0.617.
- The training cache also has duplicate channels in 58 of 69 datasets (usually one channel in a few sessions; some sessions have all channels identical, i.e. broken). Cache v3 removes them, and sessions left with fewer than 4 channels are skipped.

### 3. Why NMT (nm000181) fails
Diagnostics (probe `nmt`), NMT vs ds002721 (same 10-20 layout):
- **Positions are correct:** 0.0 cm from the template. Shuffling them drops spline from 0.64 to −0.05.
- **Units are wrong** (raw sd ≈ 0.12–0.23 "µV" vs 5–35 µV on ds002721: about 100× too small). This is harmless after z-scoring.
- **Already average-referenced:** the common-mode share of variance is 0.01, against 0.25–0.27 on other datasets.
- **Spectrum is clinically band-passed:** power peaks at 2 Hz, is flat from 1 to 10 Hz, and drops five orders of magnitude between 30 and 40 Hz. There is no 1/f drift.
  - Autocorrelation at 50 ms is 0.06 (ds002721: 0.52).
  - Neighbouring electrodes (4–7 cm) correlate 0.49 (ds002721: 0.78). The field is less smooth, so spline is weak.

Tests on other datasets with the run-2 model:
- **Average reference (`car`) does not hurt M2** more than the bar: ds002721 0.915 vs bar 0.919, FACED 0.925 vs 0.920, ds004706 0.893 vs 0.896.
- **A 1.5–35 Hz band-pass (`bp`) reproduces the NMT forecasting failure exactly:**
  - Persistence drops to about −0.05.
  - Ridge AR stays at 0.44–0.49.
  - M2 collapses from about 0.52 to **0.10–0.15** on all four datasets tested.
  - Spatial scores barely move (M2 vs bar: ds002721 0.926 vs 0.927, FACED 0.891 vs 0.911).
- **So M2's forecasting learned slow-drift continuation, not general dynamics.** The remaining NMT spatial gap (0.62 vs 0.69) is in line with sparse 10-20 caps: M1 found ridge beats spline by about 0.1 below 24 channels, and M2 recovers about 60% of that.

### Fix (ready, not yet trained)
- Cache v3: v4 cleaning plus de-duplicated channels.
- Training augmentation `p_spec=0.3`: a random recording filter (high-pass 0.5–3 Hz and/or low-pass 20–40 Hz) applied to the target and calibration windows. The aim is to make the model learn dynamics that hold across filter settings.

## Run 3 (2026-12-10/11): cleaned cache + spectral augmentation
- **Setup:** same as run 2, plus cache v3 (notch, de-duplicated channels) and `p_spec=0.3` (random high-pass 0.5–3 Hz and/or low-pass 20–40 Hz).
- **Training:** 30k steps, 2.3 h on L4.
- **Evaluation:** eval v4.

| Dataset | ch | spline | bar | run 2 M2+cal | run 3 M2 no cal | run 3 M2+cal | run 3 coverage ±1σ/±2σ (run 2) |
|---|---|---|---|---|---|---|---|
| nm000250 | 27 | 0.942 | 0.942 | 0.955 | 0.954 | **0.955** | 0.74/0.95 (0.73/0.95) |
| nm000244 | 16 | 0.642 | 0.701 | 0.713 | 0.704 | **0.712** | 0.74/0.94 (0.70/0.92) |
| ds005505 | 32 | 0.800 | **0.840** | 0.815 | 0.808 | 0.817 | 0.78/0.96 |
| ds004706 | 32 | 0.883 | 0.908 | 0.915 | 0.913 | **0.919** | 0.74/0.96 |
| ds002721 | 19 | 0.887 | 0.932 | 0.935 | 0.935 | **0.937** | 0.71/0.95 (0.67/0.94) |
| ds005262 | 8 | 0.546 | **0.721** | 0.631 | 0.626 | 0.639 | 0.71/0.93 (0.58/0.83) |
| FACED | 26 | 0.828 | 0.878 | 0.877 | 0.876 | **0.884** | 0.70/0.95 |
| NMT | 20 | 0.555 | **0.689** | 0.617 | 0.607 | 0.625 | 0.69/0.94 (0.59/0.87) |
| Sleep-EDF | 2 | 0.000 | **0.073** | 0.015 | 0.050 | 0.048 | 0.51/0.78 (0.41/0.67) |

Forecast (last 0.25 s), r:

| Dataset | persistence | ridge AR | run 2 M2 | run 3 M2 |
|---|---|---|---|---|
| ds002721 | 0.379 | 0.456 | 0.519 | **0.524** |
| FACED | 0.403 | 0.480 | 0.521 | **0.525** |
| ds004706 | 0.416 | 0.493 | 0.516 | **0.515** |
| ds005505 | 0.523 | 0.545 | 0.597 | **0.593** |
| Sleep-EDF | 0.386 | 0.442 | 0.511 | **0.506** |
| nm000250 | 0.377 | **0.481** | 0.461 | 0.451 |
| nm000244 | 0.618 | **0.717** | 0.680 | 0.681 |
| ds005262 | 0.404 | **0.726** | 0.449 | 0.446 |
| NMT | 0.042 | **0.421** | 0.193 | 0.325 |
| *1.5–35 Hz band-passed:* | | | | |
| ds002721 bp | −0.048 | **0.485** | 0.115 | 0.324 |
| FACED bp | −0.043 | **0.441** | 0.109 | 0.309 |
| ds004706 bp | −0.036 | **0.476** | 0.152 | 0.334 |
| nm000250 bp | −0.051 | **0.445** | 0.119 | 0.263 |

Reading:
- **Spatial:** zero-shot M2 beats the in-dataset bar on 5 of 9 datasets (+0.006 to +0.013) and loses on 4. The losses are the three sparsest montages (8, 20 and 2 channels) and ds005505 (−0.023). Run 3 is slightly better than run 2 almost everywhere (+0.002 to +0.008).
- **Calibration:** still small, about +0.007 r on average (largest on NMT, +0.018).
- **Uncertainty:** clearly better out of distribution. Coverage on NMT, ds005262 and Sleep-EDF moved toward the ideal 0.68/0.95.
- **Forecasting:** the filter augmentation halved the band-pass collapse (0.11–0.15 → 0.26–0.33; NMT 0.19 → 0.33), at no cost on normal data. M2 still trails ridge AR on band-passed data and on 4 of the 9 normal datasets. Ridge AR is trained inside each dataset; M2 is zero-shot.

## Scaling ladder (2026-12-11)
- **Setup:** same recipe as run 3 (cache v3, session and spectral augmentation, 30k steps, batch 64, lr 3e-4). Sizes are in `SIZES` in `m2_model.py`: XS 0.85M, S 6.46M (= run 3), M 21.5M parameters.
- **Evaluation:** eval v4 on 9 held-out datasets. Plot: `results/m2_scaling_ladder.png`.

Hidden channels, M2 + calibration, r:

| Dataset | bar | XS 25% | XS 100% | S 25% | S 100% | M 100% |
|---|---|---|---|---|---|---|
| nm000250 | 0.942 | 0.951 | 0.950 | 0.957 | 0.955 | **0.959** |
| nm000244 | 0.701 | 0.692 | 0.694 | 0.706 | 0.712 | **0.723** |
| ds005505 | **0.840** | 0.797 | 0.798 | 0.818 | 0.817 | 0.825 |
| ds004706 | 0.908 | 0.905 | 0.903 | 0.917 | 0.919 | **0.924** |
| ds002721 | 0.932 | 0.928 | 0.927 | 0.937 | 0.937 | **0.938** |
| ds005262 | **0.721** | 0.612 | 0.609 | 0.646 | 0.639 | 0.678 |
| FACED | 0.878 | 0.856 | 0.857 | 0.881 | 0.884 | **0.894** |
| NMT | **0.689** | 0.592 | 0.593 | 0.625 | 0.625 | 0.644 |
| Sleep-EDF | **0.073** | 0.009 | 0.019 | 0.058 | 0.048 | 0.070 |
| **mean** | **0.743** | 0.705 | 0.706 | 0.727 | 0.726 | 0.740 |
| calibration gain | | −0.000 | −0.001 | +0.008 | +0.007 | **+0.014** |
| forecast (mean; ridge AR 0.529) | | 0.478 | 0.476 | 0.509 | 0.507 | 0.520 |
| ±2σ coverage (ideal 0.95) | | 0.93 | 0.94 | 0.87 | 0.93 | 0.92 |

Final training loss (hidden-cell MSE, mean of the last 1,000 steps): XS 0.47, S 0.42, M 0.41.

Reading (one seed per point):
- **Held-out accuracy rises steadily with model size**, about +0.02 r for every 10× in parameters, with no sign of levelling off (XS → S +0.021, S → M +0.013). The mean gap to the in-dataset bar shrinks from −0.037 to −0.016 to −0.003.
- **The gain is largest where M2 was weakest:** ds005262 +0.039, Sleep-EDF +0.022, NMT +0.019, nm000244 +0.011.
- **Training loss barely moves from S to M (0.42 → 0.41), but held-out scores improve.** The bigger model generalises better rather than fitting the training data better.
- **Use of the calibration clip appears with size:** none at XS, +0.007 at S, +0.014 at M (doubling for 3.3× the parameters). This is the in-context-adaptation signal. It is still a third of ridge's +0.04 and comes from a single seed.
- **Data is not the limit at these sizes:** 25% (~70 h) matches 100% (279 h) for XS and S. M at 25% was not run (budget). Whether M needs more data is the next question.
- **Forecasting also improves with size** (0.48 → 0.51 → 0.52) but is still below in-dataset ridge AR (0.53).
- **Caveat:** three sizes and one seed each. A straight line through three points is a hint, not a scaling law. Two more sizes (~60M, ~200M) plus seeds would make it one.

Loss view: `results/m2_scaling_ladder_loss.png`. Data in `results/ladder_curves.json` and `results/trainlog_*.txt`.
- **Training curves:** hidden-cell MSE against training step (smoothed over 1,500 steps). XS levels off near 0.47; S and M keep falling to ~0.42 and ~0.41. The 25% runs track the 100% runs, which is the flat data curve again.
- **Held-out loss:** 1 − r², averaged over the 9 sets.
  - Hidden channels: 0.427 → 0.401 → 0.385 (bar 0.383).
  - Forecast: 0.763 → 0.734 → 0.722 (ridge AR 0.709).
- **Power-law fits through the 3 sizes:** slope −0.032 (hidden channels) and −0.017 (forecast) on log-log axes. Extrapolated, M2 would pass the bar at ~25M and ridge AR at ~60M. These are three-point fits from one seed each and need the larger sizes to confirm.

## Extended ladder on the H200 machine (2026-12-19)
- **Setup:** same recipe for every size (30k steps, batch 64, lr 3e-4). New runs on the co-researcher's H200s through `job-runner`: L 63.5M, XL 199M, a second seed for XS/S/M, and M on 25% of the data. Evaluation on the H200 reproduced the Modal scores to ≤0.0001.
- **Plots:** `results/m2_scaling_ladder_v2.png` (dots = individual runs), `results/m2_training_loss_v2.png`. Numbers: `results/ladder_ext_summary.json`.

| | XS 0.85M | S 6.5M | M 21.5M | L 63.5M | XL 199M | bar / ridge AR |
|---|---|---|---|---|---|---|
| hidden channels r (seed 0 / seed 1) | 0.706 / 0.701 | 0.726 / 0.729 | 0.740 / **0.744** | 0.741 | 0.730 | 0.743 |
| calibration gain | −0.001 / −0.000 | +0.007 / +0.013 | +0.014 / +0.018 | +0.014 | +0.006 | (ridge +0.04) |
| forecast r | 0.476 / 0.475 | 0.507 / 0.511 | 0.520 / 0.527 | 0.527 | 0.526 | 0.529 |
| final training MSE | 0.47 / 0.48 | 0.42 / 0.44 | 0.41 / 0.42 | 0.42 | 0.41 | |
| M at 25% data | | | 0.734 (gain +0.010) | | | |

Reading:
- **Gains stop at ~20M under this fixed recipe.** M ≈ L (0.742 vs 0.741, within seed spread of ±0.003); XL is lower (0.730), worse than M on 8 of 9 datasets. The "no sign of levelling off" reading and the power-law extrapolation in the section above were wrong.
- **Seed spread is small** (≤0.005 r), so the XS → S → M rise is real and the XL drop is larger than noise (one XL seed though).
- **Best single run now ties the bar:** M seed 1 at 0.744 vs 0.743. Forecasting reaches 0.527 (L) vs ridge AR 0.529.
- **Data starts to matter at 21.5M:** 25% data gives 0.734 vs 0.742, with *lower* training loss (0.409) — it fits fewer sessions better and generalises worse. At XS and S, 25% was as good as 100%.
- **Why bigger stops helping (likely, not yet tested):** every size got the same 30k steps (~1.9M examples), so L and XL are undertrained for their size, and XL's NLL (−0.43 vs M −0.45/−0.49) suggests its learning rate is too high. The data result above says the dataset (279 h) is also becoming a limit.
- **Next:** train L/XL longer with a lower learning rate (compute-optimal tokens per parameter), add data, then redo the calibration design. The scaling question is not answered by fixed-steps runs.

## Longer schedule: 90k steps (2026-12-20)
- **Before running, a bug check** (`sanity` job in job-runner): every size can overfit one batch (200M fastest); train/eval modes and bf16/fp32 agree; Modal and H200 checkpoints score the same. On identical training batches the 30k-step 200M model fit the *training* data worse than 63M/21.5M (MSE 0.433 vs 0.424/0.429), so it was undertrained, not overfitting. No bug found. One quirk fixed: `nn.TransformerEncoder` starts every layer with identical weights; each layer now gets its own init (`indep_init`, code m2-train-local-2). Gradient norm is now logged.
- **Setup:** 90k steps (3×), warmup 2,000, lr 3e-4 for S and M, 2e-4 for L, 1.5e-4 for XL; one seed each. Plots: `results/m2_scaling_ladder_long.png`, `results/m2_training_loss_long.png`. Numbers: `results/ladder_long_summary.json`.

| | S 6.5M | M 21.5M | L 63.5M | XL 199M | bar / ridge AR |
|---|---|---|---|---|---|
| hidden channels r, 30k → 90k | 0.727 → 0.748 | 0.742 → 0.761 | 0.741 → 0.757 | 0.730 → **0.762** | 0.743 |
| calibration gain, 90k | +0.023 | +0.027 | +0.024 | +0.024 | (ridge +0.04) |
| forecast r, 90k | 0.550 | 0.549 | 0.557 | **0.563** | 0.529 |
| final training MSE, 90k | 0.390 | 0.380 | 0.374 | 0.369 | |

Reading:
- **Every size now beats the bar** on hidden channels and ridge AR on forecasting. XL beats the bar on 8/9 datasets, including ds005262 (0.737 vs 0.721) and NMT (0.703 vs 0.689); only Sleep-EDF stays below (0.065 vs 0.073).
- **The 30k-step plateau was undertraining.** With 3× steps, training loss falls steadily with size (0.390 → 0.369) and XL goes from worst to best. Held-out r is still nearly flat from 21.5M up (0.761 / 0.757 / 0.762), so size helps forecasting and training fit more clearly than hidden-channel accuracy.
- **Calibration use roughly doubled** (+0.014 → +0.024 at 21.5M–200M) but is not growing with size, and is still below ridge's +0.04 → the calibration redesign is the next lever.
- **Caveats:** one seed per size (30k seed spread was ≤0.005); the 90k runs changed three things (steps, init, and lr for L/XL), so the gain is not attributed to one of them; the 25%-data result at 30k suggests data will limit further scaling.

## Early downstream signal: frozen probes (2026-12-11, diagnostic only)
`probe_tasks_modal.py`, results in `results/probe_tasks.json`.
- **Setup:** frozen features (mean and std of encoder tokens; nothing hidden, no calibration clip) feed a logistic regression with 5-fold leave-people-out. Features are normalised per person. Scores are balanced accuracy.
- **Caveat:** M2 is trained only for reconstruction, so this is a representation probe, not the model's own task. Treat it as a hint of what's there, not a verdict.

| Task (chance) | Band power | M2 0.85M | M2 6.5M | M2 21.5M | Untrained 21.5M |
|---|---|---|---|---|---|
| Sleep stage, 5 classes (20%) | 62.5% | 59.2% | 62.5% | **64.0%** | 56.8% |
| FACED emotion, 9 classes (11.1%) | **23.7%** | 18.7% | 18.6% | 20.7% | 13.2% |
| FACED valence (50%) | **62.8%** | 56.3% | 57.9% | 58.0% | 52.0% |
| FACED arousal (50%) | **53.8%** | 52.5% | 52.7% | 51.8% | 52.1% |

Shuffled-label controls are at chance everywhere.

**Reading:** pretraining clearly puts task information into the representation. Compared with the untrained model, the 21.5M model gains +7 points on sleep, +7.5 on emotion and +6 on valence. Without fine-tuning, it matches the classic features on sleep and trails them on emotion.

**Decision (Babatunde, 2026-12-11):** this early signal is enough for now. The full downstream evaluation (with and without SFT, label-efficiency curves, more tasks) waits for the final large model.

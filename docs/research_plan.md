# Research plan: an autoregressive "language model" for EEG channels

*Babatunde Ishola · draft, October 2026*

## 1. Idea in one paragraph
Treat EEG channels like tokens. Train a transformer on large amounts of unlabelled multi-channel EEG to learn how signals at different electrodes co-occur. Then use it **generatively**: given the channels a device actually records (e.g. 10 of 16), predict the missing ones, either all at once or **one channel at a time, autoregressively**, feeding each prediction back in as context. The same model could also be asked to predict the **next stretch of time** for the channels it has. If it works, a cheap low-channel headset could approximate a research-grade montage, and the pretrained model becomes a general-purpose EEG backbone.

## 2. Why: what the prework suggested
The prework (`prework/virtual-parietal/`, paper in `docs/virtual_parietal_paper.pdf`) asked whether two frontal electrodes can stand in for P3/P4.

- **Signal from frontal channels:** F3/F4 recovered P3/P4 band power at r ≈ 0.44 in unseen subjects. Much of that came from activity shared across the scalp (simply copying the frontal value gave r ≈ 0.38).
- **Virtual vs real P3/P4:** virtual P3/P4 predicted arousal about as well as real P3/P4 (58% vs 54% high/low accuracy). The gap is within noise, and probably reflects the compression acting as a regulariser rather than new information.
- **Main takeaway:** that study was the hardest version of the problem. It reconstructed 2 distant channels from 2 inputs, used only band power, and had 39 subjects. Raw signals, more input channels, nearby targets and far more data should make cross-channel prediction much stronger. This plan tests that.

## 3. Research questions
- **RQ1, cross-channel reconstruction:** given k observed channels, how accurately can a model reconstruct the raw signal of the missing ones in people it has never seen? How does accuracy depend on the number of observed channels and on the distance to the nearest one?
- **RQ2, autoregressive vs one-shot:** does reconstructing missing channels one at a time, conditioning on earlier predictions, beat predicting them all at once? Or do errors compound?
- **RQ3, temporal prediction:** given channels up to time t, how far ahead (in ms) can the model usefully forecast?
- **RQ4, usefulness:** do reconstructed channels, or the pretrained model's internal representations, improve downstream tasks (e.g. emotion or sleep classification) on low-channel inputs?

## 4. Related work (to check in depth before committing)
- **Masked-reconstruction EEG foundation models:** LaBraM (ICLR 2024), CBraMod (ICLR 2025, separate attention across space and time), EEGPT, BIOT, CoMET, REVE (2025, ~25,000 subjects, any electrode setup). These mostly use reconstruction as a *pretraining objective*, not as the end product.
- **Classical channel interpolation:** spherical-spline interpolation (standard in MNE/EEGLAB) estimates missing electrodes from scalp geometry. This is the baseline to beat.
- **Deep EEG "super-resolution" / channel upsampling:** prior work on increasing spatial resolution from low-density recordings.
- **Any-order autoregressive models in NLP:** XLNet-style permutation training, for tokens with no natural order.

**Where this work could be distinctive:** explicit, any-order, channel-by-channel *generation* as the goal, evaluated against geometric interpolation and tied to a concrete use case (upgrading low-channel devices).

## 5. Method
### Representation
- **Tokens:** each token is a short patch of one channel (e.g. 1 s at 200–250 Hz), plus an embedding of the **electrode's 3D position** and of time. Using positions instead of fixed channel IDs lets one model handle datasets with different electrode layouts.
- **Normalisation:** z-score per recording, or per subject, for the calibration setting.

### Objectives (compared, not assumed)
1. **Masked channel modelling:** hide a random subset of channels and reconstruct them all at once (one-shot).
2. **Any-order autoregressive:** randomly order the missing channels and predict each one given the observed channels plus those already predicted (XLNet-style). At inference, try nearest-first and random orders.
3. **Temporal next-patch prediction:** predict the next patch of each channel from the past.

### Architecture
A transformer with factorised attention (across channels at each time step, then across time), in the spirit of CBraMod. Start small (a few million parameters) for the pilot.

### Baselines (essential)
- **Spherical-spline interpolation:** no learning, geometry only.
- **Linear regression** from the observed channels.
- **Copy the nearest electrode.**
- **Small non-autoregressive network** with the same inputs.

### Metrics
- **Accuracy per reconstructed channel:** correlation and normalised error between the predicted and real waveform, in unseen subjects.
- **Band-power accuracy:** δ/θ/α/β/γ power of the reconstruction compared with the real signal (comparable to the prework).
- **Accuracy vs distance** to the nearest observed electrode.
- **Downstream value (RQ4):** task accuracy with real, reconstructed and missing channels.

All evaluation is **leave-subjects-out**; later, also **leave-dataset-out**.

## 6. Plan in phases
### Phase 0: pilot on FACED (data already downloaded, 39 subjects, 32 channels)
1. Hide k ∈ {1, 6, 16} channels at random (and in fixed "low-cost headset" patterns). Reconstruct the raw waveform with the baselines and a small transformer.
2. Compare one-shot with autoregressive reconstruction (RQ2).
3. Short-horizon temporal prediction: 100 ms, 250 ms, 500 ms, 1 s (RQ3).
4. **Go / no-go:** the transformer must beat spherical-spline interpolation clearly, in unseen subjects. If it doesn't, rethink before scaling.

### Phase 1: scale the data
- Pretrain on large public EEG collections, e.g. the TUH EEG Corpus, plus emotion, BCI and sleep datasets, harmonised to a common format.
- Re-run the Phase 0 evaluations, including on datasets held out from pretraining.

### Phase 2: downstream usefulness
- Fine-tune or probe the model on tasks where low-channel devices matter: emotion (FACED), sleep staging, motor imagery.
- Key test: does a 2–4 channel input plus model reconstruction beat the same input alone?

## 7. Risks and open questions
- **Interpolation ceiling:** nearby channels are highly correlated, so the model may only learn sophisticated interpolation. That still has value, but limits the "LLM" claim. The accuracy-vs-distance analysis will show this.
- **Information limits:** activity unique to a region (e.g. the P4−P3 asymmetry in the prework) can't be recovered from electrodes that don't pick it up, however large the model. Results should separate "shared" from "local" signal.
- **Errors compounding** in autoregressive generation.
- **Forecasting horizon:** EEG becomes hard to predict beyond a few hundred ms, so temporal prediction may only be useful at short range.
- **Differences between recordings:** different amplifiers, references and noise levels across datasets need careful harmonisation.
- **Compute:** Phase 1 needs GPU resources. Phase 0 runs on a laptop.

## 8. Immediate next steps
1. Literature check: confirm what LaBraM, CBraMod, REVE and EEG upsampling papers already show for channel reconstruction specifically.
2. Phase 0 code on FACED: extract raw 32-channel trials, implement the baselines, then the small transformer.
3. Write up Phase 0 results in the same short format as the prework paper.

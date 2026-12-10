# Smart Factory AI — ANN Predictive Maintenance + RNN Temperature Forecasting

A reproducible machine-learning study in two independent parts, built for the
*Projet IA* assignment:

* **Part 1 — ANN (predictive maintenance).** Binary classification of
  `Machine failure` on the genuine **AI4I 2020** dataset: three network sizes,
  nine architecture × learning-rate experiments, an evidence-based imbalance
  study, **validation-F1 model selection**, a **validation-selected decision
  threshold**, a real validation-instance demonstration, and one final test
  evaluation.
* **Part 2 — RNN (temperature forecasting).** The assignment's 6,000-point IoT
  temperature series, replicated exactly, with a chronological 70/15/15 split,
  training-only normalisation, sliding windows, the naive baseline and an
  **MLP / SimpleRNN / LSTM** comparison plus window-size experiments
  (6 / 48 / 144) and an additional common-target fairness analysis.

Every number in this repository was produced by executing the code in this
repository, and every result table is generated from the artifacts rather than
typed by hand.

---

## 1. Overview

| | |
|---|---|
| **Task 1** | Binary classification — will this machine fail? |
| **Task 2** | One-step-ahead regression — what will the temperature sensor read next? |
| **Data 1** | [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), UCI ID 601, 10,000 × 14, 3.39 % failures |
| **Data 2** | Synthetic IoT series from the assignment formula, 6,000 points, 10-minute sampling |
| **Stack** | Python 3.11–3.14, TensorFlow 2.16+ / Keras 3, scikit-learn, pandas, matplotlib |
| **Entry points** | `scripts/run_ann_pipeline.py`, `scripts/run_rnn_pipeline.py`, six notebooks |
| **Verification** | automated tests + a reload-and-recompute artifact check |

## 2. Motivation

Predictive maintenance is where a factory most directly benefits from machine
learning: a failure detected early becomes a planned intervention instead of an
unplanned stop. Two properties of the problem shape the design:

1. **Failures are rare.** With 3.39 % positives, always predicting "no failure"
   already scores 96.6 % accuracy. Accuracy therefore cannot be the objective,
   and the project selects and thresholds its model on the failure class.
2. **Sensor data are ordered in time.** A feed-forward network sees a flattened
   window with no notion of order; a recurrent network carries a hidden state
   that summarises the past. Part 2 measures whether that helps.

## 3. Method in one paragraph

```
ANN : clean → stratified 70/15/15 → one-hot + standardise (fit on train)
      → imbalance study → 9 runs (validation only) → select on val F1
      → threshold on validation predictions → retrain → test evaluated once

RNN : generate 6,000 points → chronological 4,200/900/900 → normalise (train only)
      → windows of 48 → naive baseline → MLP / SimpleRNN / LSTM
      → window grid 6 / 48 / 144 → common-target fairness check
```

Leakage control: `UDI`, `Product ID` and the failure-mode labels are excluded;
encoder and scaler are fitted on the training split only; RNN windows are built
inside each split, so no window crosses a boundary.

## 4. Key verified results

**ANN — selection (validation only)**

MEDIUM, lr 0.01, 2,689 parameters, strategy `none`, 40 epochs; validation F1
**0.6742**. The accuracy-leading rule picks the same configuration on this grid;
both are reported.

**ANN — imbalance study**

`none` 0.6531 > `class_weight` 0.6190 > `random_oversampling` 0.5797 (validation
F1). Augmentation was evaluated and **not applied** on that evidence.

**ANN — threshold and final test**

Threshold **0.33**, selected on validation predictions.

| Threshold | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| **0.33** (operational) | 0.9760 | 0.7419 | 0.4510 | 0.5610 | 0.9665 | tn 1441, fp 8, fn 28, tp 23 |
| 0.50 (comparability) | 0.9767 | 0.8333 | 0.3922 | 0.5333 | 0.9665 | tn 1445, fp 4, fn 31, tp 20 |

> **Read this honestly.** Accuracy 0.9760 is a consequence of the 3.4 % failure
> rate, not proof of good detection: the model catches 23 of 51 failures and
> **misses 28**. The system is a study, not a maintenance authority.

**RNN — window 48**

| Model | Parameters | Test MAE (normalised) | Test MAE (°C) |
|---|---:|---:|---:|
| Naive | — | 0.16498 | 0.7264 |
| MLP | 3,201 | 0.12921 | 0.5689 |
| SimpleRNN | 1,121 | 0.12608 | 0.5551 |
| LSTM | 4,385 | **0.11869** | **0.5226** |

<details>
<summary><strong>RNN — window conversion and common-target analysis</strong></summary>

| Window (history) | Test targets | Naive | MLP | LSTM | Common targets | MLP (common) | LSTM (common) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 (1 h) | 894 | 0.16323 | 0.14649 | 0.14659 | 756 | 0.14796 | 0.14757 |
| 48 (8 h) | 852 | 0.16498 | 0.12921 | **0.11869** | 756 | 0.13022 | **0.11957** |
| 144 (24 h) | 756 | 0.16536 | 0.14341 | 0.12125 | 756 | 0.14341 | 0.12125 |

Normalised MAE. Window 48 wins in both analyses, so the conclusion does not
depend on which test samples each window happened to reach.

</details>

Full tables, threshold trace and provenance:
[`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md).

## 5. Project structure

```
Smart-Factory-AI/
├── config.yaml                  # seeds, splits, architectures, learning rates, windows
├── requirements.txt
├── Projet_IA_Sujet (2).pdf      # assignment specification
├── data/
│   ├── raw/                     # ai4i2020.csv (unmodified)
│   ├── processed/ann_splits/    # exact train / val / test membership
│   └── generated/               # temperature_series.csv
├── notebooks/                   # 01–06, executed with outputs
├── src/                         # config, data, preprocessing, ann, rnn, evaluation
├── scripts/                     # pipeline runners, doc generator, verifier, notebook builder
├── models/{ann,rnn}/            # .keras models + JSON/joblib metadata
├── results/{ann,rnn}/           # CSV/JSON tables + figures
├── tests/                       # automated tests
├── presentation/                # final deck (PPTX/PDF), narration audio, script, build scripts
└── docs/                        # technical reference, compliance matrix, limitations
```

Notebooks contain no training logic — they import `src/` modules, so a notebook
figure is the same result the command-line pipeline produces.

## 6. Installation

Requires **Python 3.11–3.14** (developed and verified on 3.14.3, Windows).

```bash
git clone https://github.com/AnouerChouikhgithub/Smart-Factory-AI.git
cd Smart-Factory-AI
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies are declared with lower bounds; the exact versions used are
recorded in `results/experiment_manifest.json`.

Notebook kernel (only needed to run the notebooks):

```bash
.venv/Scripts/python.exe -m ipykernel install --user --name smartfactory-ai --display-name "Smart Factory AI"
```

## 7. Data preparation

```bash
# ANN — downloads and extracts the UCI archive on first use
.venv/Scripts/python.exe -c "from src.data.load_ann_data import download_dataset; download_dataset()"

# RNN — regenerate the synthetic series (also done by the RNN pipeline)
.venv/Scripts/python.exe -c "from src.data.temperature import generate_and_save; generate_and_save()"
```

The ANN dataset lands in `data/raw/ai4i2020.csv` (10,000 × 14, unmodified); the
RNN series in `data/generated/temperature_series.csv` (6,000 points). No path is
hardcoded — everything resolves from the repository root.

## 8. Running the pipelines

```bash
# Part 1 — ANN: Phase 1 (imbalance, 9 validation-only runs, selection, threshold)
#               then Phase 2 (retrain, one test evaluation, figures, persistence)
.venv/Scripts/python.exe scripts/run_ann_pipeline.py

# Part 2 — RNN: generation, comparison, window experiments, common-target analysis
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py

# Phase 2 only, when the nine experiments already exist
.venv/Scripts/python.exe scripts/finalize_ann.py
```

Both pipelines are deterministic (seed 42) and regenerate everything under
`results/` and `models/`.

**Notebooks** (optional — rebuild, then execute):

```bash
.venv/Scripts/python.exe scripts/build_notebooks.py
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name=smartfactory-ai notebooks/*.ipynb
```

| Notebook | Content |
|---|---|
| `01_ANN_Data_Exploration.ipynb` | source, dimensions, types, missing values, duplicates, distributions, correlations, outliers, imbalance |
| `02_ANN_Training.ipynb` | stratified split, encoder/scaler (train only), imbalance study, `model.summary()` for the three architectures, training, curves |
| `03_ANN_Experiments.ipynb` | 9 experiments, accuracy vs parameters, validation-F1 selection, threshold, validation-instance demo, final test |
| `04_RNN_Temperature_Data.ipynb` | generator, chronological split, normalisation, `fenetrer`, shapes, naive baseline |
| `05_RNN_Training.ipynb` | MLP / SimpleRNN / LSTM training and the required comparison table |
| `06_RNN_Window_Experiments.ipynb` | windows 6 / 48 / 144 and the common-target analysis |

## 9. Tests and verification

```bash
.venv/Scripts/python.exe -m pytest tests -q        # automated suite
.venv/Scripts/python.exe scripts/verify_artifacts.py   # reload every model and re-derive its metrics
```

The suite covers data integrity (10,000 × 14, 339 failures, leakage-free
features), preprocessing (scaler fitted on train only, resampling
training-only), ANN behaviour and serialisation, validation-only selection and
threshold policy, RNN generation/splitting/windowing, common-target alignment,
and consistency between tables, metadata and documentation. The artifact check
reloads the saved ANN with its preprocessing and every RNN model, recomputes
their metrics from the persisted splits/series at the recorded threshold, and
exits non-zero on any mismatch.

## 10. Regenerating documentation

```bash
.venv/Scripts/python.exe scripts/generate_docs.py
```

Rewrites every result table inside the `AUTOGEN` markers of
`docs/TECHNICAL_DOCUMENTATION.md` from the CSV/JSON artifacts, and rewrites
`results/experiment_manifest.json` (seed, configuration, software versions,
artifact paths). Figures are regenerated by the pipelines themselves.

## 11. Presentation

`presentation/` holds the final academic deliverable and the sources that
produce it:

| File | Role |
|---|---|
| `presentation/Smart_Factory_AI_Presentation.pptx` | final 13-slide deck (16:9), with speaker notes |
| `presentation/Smart_Factory_AI_Presentation.pdf` | PDF export of the same deck |
| `presentation/audio/Smart_Factory_AI_Full_Narration.mp3` | final recorded narration |
| `presentation/SPEAKER_SCRIPT.md` | the same narration as a readable script, with timings |
| `presentation/PRESENTATION_BLUEPRINT.md` | design, animation map and build instructions |
| `presentation/assets/` | charts and photography used by the deck |
| `presentation/build/` | build, claim-verification, audit, audio and render scripts |

The build scripts read `results/` at render time and `narration.py` is the single
source of the spoken text, so the deck, the notes, the script and the audio
cannot drift apart. Presentation-only dependencies (edge-tts, python-pptx,
mutagen, imageio-ffmpeg, pptx) are not part of the machine-learning
`requirements.txt`.

## 12. Known limitations

- **Single seed (42).** Deterministic within a seed; no across-seed confidence
  intervals.
- **ANN recall is the weak point.** 28 of 51 test failures are missed; accuracy
  0.9760 is dominated by the class balance.
- **No cost-weighted threshold**, no calibration analysis, no failure-mode
  breakdown.
- **The RNN series is synthetic** — stationary Gaussian noise, no drift or
  missing samples, so its MAE does not transfer to real sensor data.
- **The naive baseline is strong**, which makes the networks' absolute gains
  modest.
- **Common-target analysis drops the 96 earliest test targets** to keep
  chronology intact.

Full discussion: [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md).
The project is **not** ready for industrial deployment.

## 13. References

- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Data set].
  UCI Machine Learning Repository. <https://doi.org/10.24432/C5HS5C>
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory.
  *Neural Computation*, 9(8), 1735–1780.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning
  representations by back-propagating errors. *Nature*, 323, 533–536.
- Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization.
  *ICLR*.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
  *JMLR*, 12, 2825–2830.
- Abadi, M. et al. (2016). TensorFlow: A System for Large-Scale Machine
  Learning. *OSDI*.
- Assignment specification: `Projet_IA_Sujet (2).pdf` (in this repository).

---

## Documentation index

| Document | Purpose |
|---|---|
| [`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md) | canonical reference: datasets, methodology, generated result tables, artifacts, reproduction |
| [`docs/ACADEMIC_REQUIREMENTS_COMPLIANCE.md`](docs/ACADEMIC_REQUIREMENTS_COMPLIANCE.md) | requirement-by-requirement matrix against the assignment |
| [`docs/LIMITATIONS_AND_FUTURE_WORK.md`](docs/LIMITATIONS_AND_FUTURE_WORK.md) | honest limitations and next steps |

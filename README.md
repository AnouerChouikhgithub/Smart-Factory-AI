# Smart Factory AI — ANN + RNN

Machine-learning foundation of the Smart Factory AI project:

* **Part 1 — ANN (predictive maintenance):** binary classification of machine
  failure on the genuine **AI4I 2020** dataset, with three network sizes, nine
  learning-rate experiments, an imbalance study, **validation-F1 model
  selection**, a **validation-selected decision threshold**, a real
  validation-instance demonstration and a single final test evaluation.
* **Part 2 — RNN (temperature forecasting):** the professor's 6,000-point IoT
  temperature series, chronological 70/15/15 split, training-only
  normalisation, sliding windows, the naive baseline and an
  **MLP / SimpleRNN / LSTM** comparison plus window-size experiments
  (6 / 48 / 144 measurements), with an additional **common-test-target**
  fairness analysis.

Methodological audit and corrections are documented in
[`docs/SCIENTIFIC_AUDIT_REPORT.md`](docs/SCIENTIFIC_AUDIT_REPORT.md).

All reported numbers were produced by executing this code. See
[`docs/TECHNICAL_DOCUMENTATION.md`](docs/TECHNICAL_DOCUMENTATION.md) for the
full methodology, results and discussion, and
[`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md) for the
verified status of every deliverable.

---

## Project structure

```
Smart-Factory-AI/
├── config.yaml                  # seeds, splits, architectures, learning rates, windows
├── requirements.txt
├── data/
│   ├── raw/                     # ai4i2020.csv (original, unmodified) + archive
│   ├── processed/ann_splits/    # train.csv, val.csv, test.csv (exact membership)
│   └── generated/               # temperature_series.csv
├── notebooks/                   # 01-06, executed with outputs
├── src/
│   ├── config.py
│   ├── data/          load_ann_data.py, temperature.py
│   ├── preprocessing/ ann_preprocessing.py, rnn_preprocessing.py
│   ├── ann/           models.py, train.py, experiments.py, evaluate.py
│   ├── rnn/           models.py, train.py, experiments.py
│   └── evaluation/    metrics.py, plots.py
├── scripts/                     # run_ann_pipeline.py, run_rnn_pipeline.py,
│                                # finalize_ann.py, generate_docs.py,
│                                # verify_artifacts.py, build_notebooks.py
├── models/{ann,rnn}/            # .keras models + preprocessing artifacts
├── results/{ann,rnn}/           # CSV / JSON tables and PNG figures
├── tests/                       # automated tests (data, preprocessing, ANN, RNN, results)
└── docs/
```

Notebooks contain no training logic — they call the modules above, so a figure
in a notebook is the same result the command-line pipeline produces.

---

## Installation

Requires **Python 3.11 – 3.14** (developed and verified on 3.14.3, Windows).

```bash
# from the project root
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt      # Windows
# source .venv/bin/activate && pip install -r requirements.txt    # Linux / macOS
```

Register the notebook kernel (only needed to run the notebooks):

```bash
.venv/Scripts/python.exe -m ipykernel install --user --name smartfactory-ai --display-name "Smart Factory AI"
```

---

## Dataset download

The ANN dataset is **downloaded automatically** by
`src/data/load_ann_data.py` from the official UCI archive:

* Page: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
* Archive: `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip`

It is stored as `data/raw/ai4i2020.csv` (10,000 rows × 14 columns, unmodified).
To refresh it manually:

```bash
.venv/Scripts/python.exe -c "from src.data.load_ann_data import download_dataset; download_dataset(force=True)"
```

The RNN series is not downloaded: it is generated from the professor's formula
by `src/data/temperature.py` (`data/generated/temperature_series.csv`).

---

## Running the experiments

```bash
# Part 1 - ANN: Phase 1 (EDA, split, imbalance study, 9 validation-only
#               experiments, validation-F1 selection) then Phase 2 (threshold
#               selection on validation, ONE test evaluation, persistence)
.venv/Scripts/python.exe scripts/run_ann_pipeline.py

# Part 2 - RNN: generation, comparison (naive/MLP/SimpleRNN/LSTM),
#               window experiments 6/48/144 (prescribed) + common-target
#               fairness analysis, persistence
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py

# Regenerate every result table in the documentation from the artifacts
.venv/Scripts/python.exe scripts/generate_docs.py
```

Both training pipelines are deterministic (fixed seeds) and regenerate
everything under `results/` and `models/`. The ANN test split is read only by
Phase 2, after model and threshold selection are frozen; the archived
exploratory table that scored all nine candidates on test lives under
`results/ann/historical/` and was not used for selection.

If the nine ANN experiments have already been executed and only the final
evaluation/persistence step needs to be redone:

```bash
.venv/Scripts/python.exe scripts/finalize_ann.py
```

### Running the notebooks

```bash
# regenerate the notebook sources from scripts/build_notebooks.py
.venv/Scripts/python.exe scripts/build_notebooks.py

# execute them in place (outputs + figures are rendered into the notebooks)
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name=smartfactory-ai notebooks/*.ipynb
```

| Notebook | Content |
|---|---|
| `01_ANN_Data_Exploration.ipynb` | source, dimensions, types, missing values, duplicates, distributions, correlations, outliers, target imbalance |
| `02_ANN_Training.ipynb` | stratified split, encoder/scaler (train-only), imbalance study, `model.summary()` for the 3 architectures, training of the selected model, curves |
| `03_ANN_Experiments.ipynb` | the 9 validation-only experiments, validation-accuracy vs parameters, validation-F1 selection versus accuracy-leader, threshold selection, validation-instance demo, final test evaluation |
| `04_RNN_Temperature_Data.ipynb` | generation formula, chronological split, normalisation, `fenetrer`, shapes, naive baseline |
| `05_RNN_Training.ipynb` | MLP / SimpleRNN / LSTM training and the required comparison table (normalised and Celsius MAE) |
| `06_RNN_Window_Experiments.ipynb` | windows 6 / 48 / 144 for MLP and LSTM, plus the common-target fairness analysis |

---

## Running the tests

```bash
.venv/Scripts/python.exe -m pytest tests -v
```

The suite covers data integrity, preprocessing (including proof that the scaler
is fitted on the training split only and that oversampling/class weights use
training labels only), ANN behaviour/serialization, validation-only selection,
validation-only threshold optimisation, RNN generation/splitting/windowing,
common-target alignment and consistency between result tables, metadata and the
documentation. Last result is saved in `results/TEST_RESULTS.txt`.

### Verifying the persisted artifacts

```bash
.venv/Scripts/python.exe scripts/verify_artifacts.py
```

Reloads the saved ANN (with its preprocessing) and the RNN models, recomputes
their test metrics from the persisted splits/series at the recorded decision
threshold, checks the metadata is complete, and verifies the common-target
models on their identical targets. Last result is saved in
`results/ARTIFACT_VERIFICATION.txt`.

---

## Generated artifacts

**Results**

| Path | Content |
|---|---|
| `results/ann/dataset_overview.json` | dataset facts (rows, columns, dtypes, target counts, features) |
| `results/ann/cleaning_report.json` | missing values / duplicates found and removed |
| `results/ann/splits_overview.json` | split shapes, input dimension, positive rates |
| `results/ann/imbalance_strategy_comparison.csv` | the three imbalance strategies scored on validation |
| `results/ann/ann_experiments.csv` | the 9 development experiments — training/validation metrics only, no test column |
| `results/ann/tables/ann_experiment_summary.csv` | report-ready comparison table |
| `results/ann/selected_model.json` | selected configuration, criterion and the accuracy-leading comparison |
| `results/ann/threshold_optimization.{csv,json}` | every candidate threshold and its validation metrics |
| `results/ann/validation_prediction.json` | the real validation instance, its inputs, probabilities and threshold |
| `results/ann/final_test_evaluation.txt` / `final_evaluation.json` | final test metrics at the selected threshold and at 0.5 |
| `results/ann/test_classification_report.json` | per-class precision / recall / F1 |
| `results/ann/historical/` | archived pre-correction exploratory table (test metrics for all 9), not used for selection |
| `results/experiment_manifest.json` | seed, configuration, software versions, source-artifact paths |
| `results/rnn/dataset_generation.json` | formula, seed, series statistics |
| `results/rnn/windowing_metadata.json` | window, boundaries, shapes, normalisation |
| `results/rnn/model_comparison.csv` | Naive / MLP / SimpleRNN / LSTM (normalised and Celsius MAE) |
| `results/rnn/window_experiments.csv` | prescribed windows 6 / 48 / 144, with the number of test targets |
| `results/rnn/common_target_window_experiments.csv` | additional fairness analysis on identical test targets |
| `results/*/figures/*.png` | all figures (EDA, curves, confusion matrix, ROC, forecasts) |

**Models**

| Path | Content |
|---|---|
| `models/ann/best_ann_model.keras` | selected ANN |
| `models/ann/preprocessor.joblib` | fitted encoder + scaler |
| `models/ann/features.json` | feature order, raw columns and exclusions |
| `models/ann/training_config.json` | architecture, features, preprocessing reference, strategy, LR, **threshold + rule**, selection criterion, seed, validation and test metrics |
| `models/rnn/{mlp,simplernn,lstm}_w48.keras` | the three forecasting models |
| `models/rnn/rnn_config.json` | architecture per model, window, normalisation, training settings, seed, MAE in both units |
| `models/rnn/*_w6.keras`, `*_w144.keras` | prescribed window-experiment models |
| `models/rnn/*_commontarget.keras` | common-target fairness-analysis models |

---

## Key results (measured)

**ANN — 9 development experiments** (`results/ann/tables/ann_experiment_summary.csv`,
validation data only, no test access). Validation accuracy stays between
0.9700 and 0.9807 for 161 → 11,521 parameters, while validation F1 spans
0.4000–0.6742. Selected by validation F1: **MEDIUM, lr = 0.01, 2,689
parameters, val F1 0.6742, val recall 0.5882, val accuracy 0.9807**. The
accuracy-leading rule picks the same configuration on this grid; both are
reported.

**ANN — threshold and final test** (`results/ann/final_evaluation.json`). The
threshold is chosen on validation predictions only: **0.33** (validation F1
0.6742 → 0.7010). Final test at 0.33: accuracy 0.9760, precision 0.7419,
recall 0.4510, F1 0.5610, ROC-AUC 0.9665 (tn 1441, fp 8, fn 28, tp 23). At the
conventional 0.5 the same model gives accuracy 0.9767, precision 0.8333,
recall 0.3922, F1 0.5333.

**ANN — imbalance study.** `none` (validation F1 0.6531) beat `class_weight`
(0.6190) and `random_oversampling` (0.5797), so augmentation was not applied;
the evidence is documented rather than assumed.

**RNN — comparison at window 48** (`results/rnn/model_comparison.csv`):

| Model | Parameters | Test MAE (normalised) | Test MAE (°C) |
|---|---:|---:|---:|
| Naive | — | 0.16498 | 0.7264 |
| MLP | 3,201 | 0.12921 | 0.5689 |
| SimpleRNN | 1,121 | 0.12608 | 0.5551 |
| LSTM | 4,385 | **0.11869** | **0.5226** |

**RNN — window experiments.** Prescribed evaluation: best at 48 for both models
(MLP 0.12921, LSTM 0.11869); 6 degrades to ≈0.1466, 144 does not improve
(0.12125). The additional common-target analysis (identical 756 test targets
for every window) reproduces the same ordering: window 6 → 0.14757 (LSTM),
48 → 0.11957, 144 → 0.12125.

---

## Implementation status

| Deliverable | Status |
|---|---|
| Clean, documented architecture | ✅ done |
| Genuine AI4I dataset acquired and explored | ✅ done (10,000 × 14) |
| ANN preprocessing pipeline | ✅ done (stratified 70/15/15, train-only fit) |
| Imbalance analysis + augmentation justification | ✅ done (3 strategies, evidence-based decision) |
| Three ANN architectures | ✅ done (161 / 2,689 / 11,521 params) |
| Nine ANN experiments executed (validation only) | ✅ done |
| Validation accuracy vs parameters plot | ✅ done |
| Model selection on validation F1 + accuracy-leader comparison | ✅ done (MEDIUM, lr 0.01, val F1 0.6742) |
| Validation-based decision threshold | ✅ done (0.33) |
| Validation-instance prediction from a real sample | ✅ done (UDI 5062, p=0.9760, pred Failure) |
| Final ANN test evaluation (single, after selection) | ✅ done (recall 0.4510, F1 0.5610) |
| Exact professor-provided RNN data | ✅ done (tested for exact equality) |
| Chronological 70/15/15 split | ✅ done (4200 / 900 / 900) |
| Training-only normalisation | ✅ done (mu 22.0530, sigma 4.4029) |
| Sliding-window function implemented and tested | ✅ done |
| Naive baseline evaluated | ✅ done (0.16498) |
| MLP, SimpleRNN, LSTM | ✅ done |
| Parameter counts and test-MAE comparison | ✅ done |
| Window experiments 6 / 48 / 144 (prescribed) | ✅ done |
| Common-test-target fairness analysis | ✅ done (756 identical targets) |
| ANN and RNN models saved and reloadable | ✅ done (reload tests pass) |
| Automated tests executed | ✅ done (80 passed) |
| README, technical documentation and audit report | ✅ done (tables generated from artifacts) |

**Execution logs** (kept as evidence):
`results/logs/ann_pipeline_corrected.log`,
`results/logs/rnn_pipeline_corrected.log`,
`results/logs/notebooks_execution.log`, `results/logs/pip_install.log`.
Earlier logs are kept alongside them.

**Out of scope and deliberately not started:** presentation slides, Streamlit
dashboard, MQTT/ESP32 hardware, any frontend or extra models.

**Not executed / not claimed:** no experiments were skipped, and no result in
this repository was estimated by hand. Every table value comes from an executed
script and can be regenerated with the commands above.

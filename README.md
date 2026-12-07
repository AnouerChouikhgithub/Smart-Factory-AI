# Smart Factory AI — ANN + RNN

Machine-learning foundation of the Smart Factory AI project:

* **Part 1 — ANN (predictive maintenance):** binary classification of machine
  failure on the genuine **AI4I 2020** dataset, with three network sizes, nine
  learning-rate experiments, an imbalance study, a real validation-instance
  demonstration and a final test evaluation.
* **Part 2 — RNN (temperature forecasting):** the professor's 6,000-point IoT
  temperature series, chronological 70/15/15 split, training-only
  normalisation, sliding windows, the naive baseline and an
  **MLP / SimpleRNN / LSTM** comparison plus window-size experiments
  (6 / 48 / 144 measurements).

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
│                                # finalize_ann.py, build_notebooks.py
├── models/{ann,rnn}/            # .keras models + preprocessing artifacts
├── results/{ann,rnn}/           # CSV / JSON tables and PNG figures
├── tests/                       # 56 automated tests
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
# Part 1 - ANN: EDA figures, split, imbalance study, 9 experiments,
#               validation-based selection, test evaluation, persistence
.venv/Scripts/python.exe scripts/run_ann_pipeline.py

# Part 2 - RNN: generation, comparison (naive/MLP/SimpleRNN/LSTM),
#               window experiments 6/48/144, persistence
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py
```

Both scripts are deterministic (fixed seeds) and regenerate everything under
`results/` and `models/`.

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
| `03_ANN_Experiments.ipynb` | the 9 experiments, validation-accuracy vs parameters, selection, validation-instance demo, final test evaluation |
| `04_RNN_Temperature_Data.ipynb` | generation formula, chronological split, normalisation, `fenetrer`, shapes, naive baseline |
| `05_RNN_Training.ipynb` | MLP / SimpleRNN / LSTM training and the required comparison table |
| `06_RNN_Window_Experiments.ipynb` | windows 6 / 48 / 144 for MLP and LSTM |

---

## Running the tests

```bash
.venv/Scripts/python.exe -m pytest tests -v
```

56 tests covering data integrity, preprocessing (including proof that the
scaler is fitted on the training split only), ANN behaviour/serialization and
RNN generation/splitting/windowing/serialization. Last result: **56 passed**,
saved in `results/TEST_RESULTS.txt`.

### Verifying the persisted artifacts

```bash
.venv/Scripts/python.exe scripts/verify_artifacts.py
```

Reloads the saved ANN (with its preprocessing) and the three RNN models,
recomputes their test metrics from the persisted splits/series and compares
them with the recorded results. Last result: **ALL ARTIFACTS VERIFIED**
(maximum deviation 3e-9, `results/ARTIFACT_VERIFICATION.txt`).

---

## Generated artifacts

**Results**

| Path | Content |
|---|---|
| `results/ann/dataset_overview.json` | dataset facts (rows, columns, dtypes, target counts, features) |
| `results/ann/cleaning_report.json` | missing values / duplicates found and removed |
| `results/ann/splits_overview.json` | split shapes, input dimension, positive rates |
| `results/ann/imbalance_strategy_comparison.csv` | the three imbalance strategies scored on validation |
| `results/ann/ann_experiments.csv` | the 9 experiments, all metrics, timings, histories summary |
| `results/ann/tables/ann_experiment_summary.csv` | report-ready comparison table |
| `results/ann/selected_model.json` | winning configuration and selection rule |
| `results/ann/validation_prediction.json` | the real validation instance, its inputs and probabilities |
| `results/ann/final_test_evaluation.txt` / `final_evaluation.json` | final test metrics |
| `results/ann/test_classification_report.json` | per-class precision / recall / F1 |
| `results/rnn/dataset_generation.json` | formula, seed, series statistics |
| `results/rnn/windowing_metadata.json` | window, boundaries, shapes, normalisation |
| `results/rnn/model_comparison.csv` | Naive / MLP / SimpleRNN / LSTM |
| `results/rnn/window_experiments.csv` | MLP and LSTM for windows 6 / 48 / 144 |
| `results/*/figures/*.png` | all figures (EDA, curves, confusion matrix, ROC, forecasts) |

**Models**

| Path | Content |
|---|---|
| `models/ann/best_ann_model.keras` | selected ANN |
| `models/ann/preprocessor.joblib` | fitted encoder + scaler |
| `models/ann/features.json` | input feature list and exclusions |
| `models/ann/training_config.json` | architecture, LR, epochs, early stopping, metrics |
| `models/rnn/{mlp,simplernn,lstm}_w48.keras` | the three forecasting models |
| `models/rnn/rnn_config.json` | normalisation parameters, window, MAE per model |
| `models/rnn/*_w6.keras`, `*_w144.keras` | window-experiment models |

---

## Key results (measured)

**ANN — 9 experiments** (`results/ann/tables/ann_experiment_summary.csv`).
Validation accuracy stays between 0.9700 and 0.9807 for 161 → 11,521
parameters. Selected by validation: **MEDIUM, lr = 0.01, 2,689 parameters,
val acc 0.9807**. Test: accuracy 0.9767, precision 0.8333, recall 0.3922,
F1 0.5333, ROC-AUC 0.9665 (tn 1445, fp 4, fn 31, tp 20).

**ANN — imbalance study.** `none` (F1 0.6531) beat `class_weight` (0.6190) and
`random_oversampling` (0.5797) on validation, so augmentation was not applied;
the evidence is documented rather than assumed.

**RNN — comparison at window 48** (`results/rnn/model_comparison.csv`):

| Model | Parameters | Test MAE (norm.) |
|---|---:|---:|
| Naive | — | 0.16498 |
| MLP | 3,201 | 0.12921 |
| SimpleRNN | 1,121 | 0.12608 |
| LSTM | 4,385 | **0.11869** |

**RNN — window experiments.** Best at 48 for both models (MLP 0.12921,
LSTM 0.11869); a 6-measurement window degrades to ≈0.1466 (close to naive), and
144 does not improve on 48.

---

## Implementation status

| Deliverable | Status |
|---|---|
| Clean, documented architecture | ✅ done |
| Genuine AI4I dataset acquired and explored | ✅ done (10,000 × 14) |
| ANN preprocessing pipeline | ✅ done (stratified 70/15/15, train-only fit) |
| Imbalance analysis + augmentation justification | ✅ done (3 strategies, evidence-based decision) |
| Three ANN architectures | ✅ done (161 / 2,689 / 11,521 params) |
| Nine ANN experiments executed | ✅ done |
| Validation accuracy vs parameters plot | ✅ done |
| Validation-instance prediction from a real sample | ✅ done (UDI 5062, p=0.9760) |
| Final ANN test evaluation | ✅ done |
| Exact professor-provided RNN data | ✅ done (tested for exact equality) |
| Chronological 70/15/15 split | ✅ done (4200 / 900 / 900) |
| Training-only normalisation | ✅ done (mu 22.0530, sigma 4.4029) |
| Sliding-window function implemented and tested | ✅ done |
| Naive baseline evaluated | ✅ done (0.16498) |
| MLP, SimpleRNN, LSTM | ✅ done |
| Parameter counts and test-MAE comparison | ✅ done |
| Window experiments 6 / 48 / 144 | ✅ done |
| ANN and RNN models saved and reloadable | ✅ done (reload tests pass) |
| Automated tests executed | ✅ done (56 passed) |
| README and technical documentation | ✅ done |

**Execution logs** (kept as evidence): `results/logs/ann_pipeline.log`,
`results/logs/rnn_pipeline.log`, `results/logs/notebooks_execution.log`,
`results/logs/pip_install.log`.

**Out of scope and deliberately not started:** presentation slides, Streamlit
dashboard, MQTT/ESP32 hardware, any frontend or extra models.

**Not executed / not claimed:** no experiments were skipped, and no result in
this repository was estimated by hand. Every table value comes from an executed
script and can be regenerated with the commands above.

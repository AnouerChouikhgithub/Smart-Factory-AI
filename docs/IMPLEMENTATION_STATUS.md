# Implementation Status — Smart Factory AI (ANN + RNN)

_Last verified: 2026-12-07. Every status below corresponds to an executed
command whose output is present in the repository._

## Environment

| Item | Value |
|---|---|
| OS | Windows (Git Bash), CPU training |
| Python | 3.14.3 (`.venv`) |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| Other | scikit-learn, imbalanced-learn, pandas, numpy, matplotlib, seaborn, PyYAML, joblib, pytest |
| Seed | 42 (global, stored in `config.yaml`) |
| GPU | NVIDIA RTX 3050 4 GB present; the installed TensorFlow build runs on CPU, which is sufficient for these model sizes |

---

## Stage 1 — Audit and foundation

| Task | Status | Evidence |
|---|---|---|
| Inspect project directory | ✅ | Only `Projet_IA_Sujet (2).pdf` and `.freebuff/` existed; PDF text extracted and used as the specification |
| Modular architecture (`src/`, `notebooks/`, `models/`, `results/`, `tests/`, `docs/`) | ✅ | repository tree |
| Central `config.yaml` + `src/config.py` | ✅ | `config.yaml`, `src/config.py` |
| Dependency install in isolated venv | ✅ | `.venv`, `requirements.txt`, `pip_install.log` (exit 0) |
| Explainable, seeded execution | ✅ | `set_global_seeds` + `tf.keras.utils.set_random_seed` + `enable_op_determinism` |

## Stage 2 — ANN data acquisition and preprocessing

| Task | Status | Evidence |
|---|---|---|
| Genuine AI4I 2020 dataset downloaded | ✅ | `data/raw/ai4i2020.csv`, 10,000 × 14, 339 failures |
| Dataset overview documented | ✅ | `results/ann/dataset_overview.json` |
| EDA figures (distributions, Type, target balance, correlation, outliers) | ✅ | `results/ann/figures/01–05` |
| Cleaning (missing / duplicates) | ✅ | `results/ann/cleaning_report.json` (0 missing, 0 duplicates) |
| Feature selection without leakage | ✅ | `src/data/load_ann_data.py:select_features`, tested |
| Stratified 70/15/15 split | ✅ | `data/processed/ann_splits/`, 7000 / 1500 / 1500 |
| Encoder + scaler fitted on train only | ✅ | `src/preprocessing/ann_preprocessing.py`, tested |
| Imbalance study (3 strategies, validation only) | ✅ | `results/ann/imbalance_strategy_comparison.csv`, selected `none` |

## Stage 3 — ANN experiments and evaluation

| Task | Status | Evidence |
|---|---|---|
| Three architectures (SMALL / MEDIUM / LARGE) | ✅ | `src/ann/models.py`, 161 / 2,689 / 11,521 params |
| 9 experiments (3 architectures × 3 learning rates) | ✅ | `results/ann/ann_experiments.csv` |
| Comparison table | ✅ | `results/ann/tables/ann_experiment_summary.csv` |
| Validation accuracy vs parameters figure | ✅ | `results/ann/figures/09_params_vs_val_accuracy.png` |
| Model selection on validation only | ✅ | `results/ann/selected_model.json` (MEDIUM, lr 0.01, val acc 0.9807) |
| Validation-instance demonstration (real sample) | ✅ | `results/ann/validation_prediction.json` (UDI 5062, truth 1, pred 1, p 0.9760) |
| Final test evaluation + confusion matrix + ROC | ✅ | `results/ann/final_test_evaluation.txt`, figures 10–12 |
| Persisted model + preprocessing + config | ✅ | `models/ann/` |

## Stage 4 — RNN data

| Task | Status | Evidence |
|---|---|---|
| Professor's generator (verbatim, seed 42) | ✅ | `src/data/temperature.py`, `data/generated/temperature_series.csv` |
| Exact-equality test against the literal formula | ✅ | `tests/test_rnn.py::test_generation_matches_professor_formula` |
| Chronological 70/15/15 split | ✅ | 4200 / 900 / 900 |
| Training-only normalisation | ✅ | mu 22.0530, sigma 4.4029 |
| `fenetrer` completed + dimensions verified | ✅ | `(4152, 48, 1)` / `(852, 48, 1)` |
| Naive baseline | ✅ | test MAE 0.16498 |

## Stage 5 — RNN models and window experiments

| Task | Status | Evidence |
|---|---|---|
| MLP / SimpleRNN / LSTM (15 epochs, batch 64) | ✅ | `results/rnn/model_comparison.csv` |
| Required comparison table | ✅ | Naive 0.16498 · MLP 0.12921 · SimpleRNN 0.12608 · LSTM 0.11869 |
| Window experiments 6 / 48 / 144 (MLP + LSTM) | ✅ | `results/rnn/window_experiments.csv` |
| Actual-vs-predicted plots per configuration | ✅ | `results/rnn/figures/04*, 05*` |
| Models persisted | ✅ | `models/rnn/*.keras`, `models/rnn/rnn_config.json` |

## Stage 6 — Tests, notebooks, documentation

| Task | Status | Evidence |
|---|---|---|
| Automated test suite | ✅ | `tests/` — **56 passed**, `results/TEST_RESULTS.txt` |
| Six notebooks generated and executed | ✅ | `notebooks/*.ipynb` with outputs (see `logs_notebooks.log`) |
| Technical documentation | ✅ | `docs/TECHNICAL_DOCUMENTATION.md` |
| README (install, data, commands, artifacts, status) | ✅ | `README.md` |

---

## Errors encountered and resolved

| # | Error | Cause | Fix | Verified |
|---|---|---|---|---|
| 1 | `ValueError: Found input variables with inconsistent numbers of samples: [13526, 7000]` | Training metrics were computed against the original 7,000 training rows while random oversampling produced 13,526 rows | Compute training metrics on the arrays actually fed to `fit` | Re-run of the pipeline succeeded |
| 2 | `KeyError: 'val_accuracy'` in the ranking step | Nested validation metrics were not flattened into the results table | `flatten_record` now emits `val_accuracy`, `val_precision`, `val_recall`, `val_f1`, `val_roc_auc` | Table contains all columns; ranking works |
| 3 | `TypeError: RocCurveDisplay.from_predictions() got an unexpected keyword argument 'color'` | sklearn API change in the installed version | ROC plotted explicitly from `roc_curve` | `11_roc_curve.png` produced |
| 4 | `TypeError: unsupported format string passed to function.__format__` | Local `auc` import shadowed the `auc` argument | Imported as `area_under_curve` | Figure regenerated |
| 5 | `ValueError: could not convert string to float: 'L'` | The demonstration tried to cast the categorical `Type` column to float | Raw values split into `raw_feature_values` (numeric) and `categorical_values` | `validation_prediction.json` written |
| 6 | 2 failing tests (encoded-column offset, Keras 3 metric objects) | Tests assumed the wrong column offset and that `model.metrics` returns strings | Tests use the last N numerical columns and `model.get_compile_config()` | 56 passed |
| 7 | 1 failing test (validation mean check) | Per-feature offsets cancelled, making the assertion meaningless | Test now reproduces `transform` by hand from `scaler.mean_`/`scaler.scale_` | 56 passed |

---

## Deliberately out of scope (not started)

Presentation/slides, Streamlit dashboard, MQTT/ESP32/hardware, frontends,
additional models, live-monitoring simulations, backend infrastructure.

## Known limitations

See section 16 of `docs/TECHNICAL_DOCUMENTATION.md` (imbalance trade-off,
feature ceiling, single seed per configuration, boundary policy for windows,
strong naive baseline).

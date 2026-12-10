# Academic Requirements Compliance

**Authoritative specification:** `Projet_IA_Sujet (2).pdf` (2 pages, French),
present in the repository root. It was decoded from the PDF (`ASCII85` +
`Flate` streams) and read in full; the requirement text below paraphrases it
without adding anything that is not in the assignment.

**Verification basis:** source code, the six executed notebooks, the CSV/JSON
artifacts, the figures, and the automated tests. A requirement is marked PASS
only when the required *result* is produced and visible in a deliverable — not
merely because a related function exists.

**Legend:** PASS = implemented and produced, evidence located.
PARTIAL = produced but with a stated gap. FAIL = not produced.
N/A = not required by the assignment.

---

## Part 1 — ANN (predictive maintenance)

| # | Requirement (assignment) | Implementation | Evidence | How verified | Status |
|---|---|---|---|---|---|
| A1 | Choose a dataset; present source, number of samples, input variables, target (classification or regression) | `src/data/load_ann_data.py::dataset_overview` | `notebooks/01` §1–2 (source URL, 10,000 × 14, target `Machine failure`, target counts); `results/ann/dataset_overview.json`; [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §2 | Re-read the raw CSV and the artifact; counts match (10,000 rows, 339 failures) | **PASS** |
| A2 | Handle missing values and duplicates | `src/preprocessing/ann_preprocessing.py::clean_dataset` | `notebooks/01` §2, §8; `results/ann/cleaning_report.json` (0 missing, 0 duplicates removed) | Pipeline records the counts; code implements median/mode imputation and duplicate removal for dirtier input | **PASS** |
| A3 | Encode categorical variables; normalise/standardise numeric ones | `build_preprocessor` (`OneHotEncoder` + `StandardScaler`) | `notebooks/02` §2 (input dim 8, feature names, train mean ≈ 0 / std ≈ 1); `results/ann/splits_overview.json` | `tests/test_preprocessing.py` asserts one-hot columns, unseen-category handling and scaler fitted on train only | **PASS** |
| A4 | Clear Train / Validation / Test split | `split_dataset` (two-stage stratified, seed 42) | `notebooks/02` §1; `data/processed/ann_splits/*.csv`; `results/ann/splits_overview.json` (7,000 / 1,500 / 1,500) | Tests assert sizes, disjoint UDI sets and preserved failure rate in all three splits | **PASS** |
| A5 | Justify augmentation if the dataset is imbalanced or too small; if applied, show the before/after distribution | `run_imbalance_study` | `notebooks/02` §3; `results/ann/imbalance_strategy_comparison.csv`; `imbalance_strategy.json`; `results/ann/figures/07_oversampling_before_after.png`; [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §5 | Three strategies trained on validation; before/after distributions recorded. **Decision: augmentation not applied** because validation F1 is worse (0.6531 none vs 0.6190 / 0.5797) | **PASS** (justified non-application, with the required before/after evidence produced for the comparison) |
| A6 | Display the ANN architecture: layers, neurons, activations, optimizer, loss (schema or `model.summary()`) | `src/ann/models.py` | `notebooks/02` §4 — `model.summary()` printed for SMALL / MEDIUM / LARGE, with parameter counts; `docs/TECHNICAL_DOCUMENTATION.md` §7 table | Notebook output contains the three summaries; parameter counts verified against saved model (161 / 2,689 / 11,521) | **PASS** |
| A7 | Present training results (Train) and final evaluation (Test) | `run_experiment`, `final_evaluation` | `notebooks/02` §6 (validation, development); `notebooks/03` §2 (train + validation for 9 runs), §6 (test); `results/ann/ann_experiments.csv`; `final_evaluation.json`; `final_test_evaluation.txt` | Artifact values re-derived by `verify_artifacts.py`; train/validation/test columns present | **PASS** |
| A8 | Demonstration on one validation instance: real input values, ground truth, prediction with confidence | `_validation_demonstration` | `notebooks/03` §5 (UDI 5062, raw sensor values, truth Failure, predicted Failure, P = 0.9760); `results/ann/validation_prediction.json` | JSON contains raw values, encoded input vector, truth, prediction, both probabilities and the threshold | **PASS** |
| A9 | Comparative table: Validation Accuracy vs parameters, at least 3 ANN variants, performance/complexity trade-off | `run_learning_rate_grid`, `plot_params_vs_accuracy` | `notebooks/03` §2–3; `results/ann/tables/ann_experiment_summary.csv`; `figures/09_params_vs_val_accuracy.png`; `TECHNICAL_DOCUMENTATION.md` §7 | Three architectures × three learning rates = 9 rows; figure shows accuracy against parameter count | **PASS** |
| A10 | Test at least 3 learning rates and compare | `config.yaml → ann.learning_rates` | Same table (§7); rates 0.01 / 0.001 / 0.0001, each appearing three times | Table has 9 rows with three distinct learning rates | **PASS** |

### Part 1 — additional integrity requirements (not requested, but enforced)

| # | Property | Evidence | Status |
|---|---|---|---|
| A11 | No target leakage through failure-mode columns | `config.yaml → ann.excluded_columns`; `select_features` raises on overlap; `tests/test_data.py` | **PASS** |
| A12 | Selection and threshold use validation data only | `results/ann/ann_experiments.csv` has no `test_*` column; `training_config.json → selection.test_set_used = false`; `tests/test_ann_selection.py` | **PASS** |
| A13 | Test evaluated once, after model and threshold are frozen | `final_evaluation` order; `final_evaluation.json` | **PASS** |

---

## Part 2 — RNN (IoT temperature series)

| # | Requirement (assignment) | Implementation | Evidence | How verified | Status |
|---|---|---|---|---|---|
| R1 | Reproduce the simulated data exactly: 10-minute sampling (144/day), daily + weekly cycles + noise, `np.random.seed(SEED)`, `N = 6000` | `src/data/temperature.py::generate_series` | `notebooks/04` §1 (N, min/max/mean/std, first values); `results/rnn/dataset_generation.json`; `data/generated/temperature_series.csv` | `tests/test_rnn.py::test_generation_matches_professor_formula` re-derives the series from the literal formula and asserts exact equality | **PASS** |
| R2 | Chronological split 70 % / 15 % / 15 % (`int(0.70*N)`, `int(0.15*N)`) | `chronological_split` | `notebooks/04` §2 (4,200 / 900 / 900; `np.allclose` against the literal slices) | Test asserts split lengths, time order preserved, and no shuffling | **PASS** |
| R3 | Normalisation computed on the training set only | `fit_normalization` | `notebooks/04` §3 (mu 22.0530, sigma 4.4029; train mean 0, std 1); `windowing_metadata.json` | Test asserts train-only fitting and that val/test are transformed, not refitted | **PASS** |
| R4 | Complete the `fenetrer` function (`X = s[i:i+fenetre]`, `y = s[i+fenetre]`) | `src/preprocessing/rnn_preprocessing.py::fenetrer` | `notebooks/04` §4 (demo on a ramp, shapes `(samples,48,1)`); source | Test checks indexing, one-step horizon, window shapes for 6/48/144, short-series error | **PASS** |
| R5 | Print the window tensor shape and compute the naive baseline MAE | `describe_windowing`, `naive_forecast_mae` | `notebooks/04` §4–5 (shapes 4,152/852/852; naive MAE 0.16498 normalised = 0.7264 °C) | Test asserts the naive formula exactly | **PASS** |
| R6 | Build MLP, SimpleRNN and LSTM exactly as prescribed (Flatten+Dense(64); SimpleRNN(32); LSTM(32); linear output) | `src/rnn/models.py` | `notebooks/05` §2 — `model.summary()` for the three models; source | Tests assert MLP parameter formula, recurrent layer presence, linear output, compile config | **PASS** |
| R7 | Run the comparison and record parameters and test MAE for MLP, SimpleRNN, LSTM, with the naive baseline | `run_model_comparison` | `notebooks/05` §3, §5 (final table `Modèle / Paramètres / MAE test`); `results/rnn/model_comparison.csv` (+ Celsius column) | Table reloaded and MAE recomputed from the saved models (`verify_artifacts.py`) | **PASS** |
| R8 | *(Exercice 2.1)* Complete `fenetrer` | Same as R4 | `notebooks/04` §4 | Same test coverage | **PASS** |
| R9 | *(Exercice 2.2)* Execute the comparison and record the table | Same as R7 | `notebooks/05` §5 | Same as R7 | **PASS** |
| R10 | *(Exercice 2.3)* Change `FENETRE` to 6 then 144, rerun, record test MAE of MLP and LSTM | `run_window_experiments` | `notebooks/06` §1–3 (pivot table per window); `results/rnn/window_experiments.csv`; `figures/05_window_experiments.png` | Six runs executed (3 windows × MLP/LSTM); MAE values match the artifact; models saved and reloadable | **PASS** |

### Part 2 — additional analyses (beyond the assignment)

| # | Property | Evidence | Status |
|---|---|---|---|
| R11 | Normalised MAE and Celsius MAE explicitly distinguished | `mae_scale` column in every CSV; `mae_unit` in `rnn_config.json`; [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §12 | **PASS** |
| R12 | Additional common-target comparison, prescribed experiment preserved | `results/rnn/common_target_window_experiments.{csv,json}`; `TECHNICAL_DOCUMENTATION.md` §13.2 | **PASS** |

---

## Summary

| Area | Requirements | PASS | PARTIAL | FAIL |
|---|---:|---:|---:|---:|
| Part 1 — ANN | 10 | 10 | 0 | 0 |
| Part 1 — integrity (extra) | 3 | 3 | 0 | 0 |
| Part 2 — RNN | 10 | 10 | 0 | 0 |
| Part 2 — extra analyses | 2 | 2 | 0 | 0 |
| **Total** | **25** | **25** | **0** | **0** |

### Notes on the two requirements that needed justification

1. **A5 (augmentation).** The assignment makes augmentation conditional ("si
   nécessaire"). The project does not skip the requirement: it runs the
   comparison, produces the before/after distribution figure, and reports the
   validation evidence that leads to *not* applying it. That is the evidenced
   answer the requirement asks for, not an omission.
2. **A9 (accuracy vs parameters).** The required comparison is produced with
   validation accuracy, exactly as asked, but the *operational* model is chosen
   on validation F1 with the accuracy-leader reported beside it. Both numbers
   are visible; the assignment's table is intact.

### Items the assignment does not require (and which are not claimed)

Multi-seed confidence intervals, cost-weighted thresholds, probability
calibration, failure-mode breakdown, deployment, dashboards and slides are
outside the assignment. See [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

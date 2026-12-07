# Scientific Audit and Methodological Correction Report

**Project:** Smart Factory AI — ANN predictive maintenance (AI4I 2020) and RNN
temperature forecasting
**Scope:** scientific correctness, reproducibility and consistency of the
existing ANN and RNN experiments only. No dashboard, frontend, hardware, MQTT
or slides were added.
**Date of the corrected executions:** 2026-12-07 (local), CPU, seed 42.
**Authoritative sources:** `results/ann/*`, `results/rnn/*`,
`results/experiment_manifest.json`. Every number below was read from those
artifacts; the tables in `docs/TECHNICAL_DOCUMENTATION.md` are generated from
them by `scripts/generate_docs.py`.

---

## 1. Initial problems identified

| # | Problem | Where |
|---|---|---|
| A1 | The nine architecture × learning-rate candidates were scored on the **test set** during the development grid (`calculate_test=True`) | `src/ann/experiments.py::run_learning_rate_grid` |
| A2 | The operational model was selected by **validation accuracy**, which is uninformative at a 3.39 % positive rate and ignores missed failures | `src/ann/experiments.py::select_best` |
| A3 | The decision threshold was **hard-coded at 0.5**; no validation-based optimisation, and no threshold stored with the model | `src/ann/train.py`, `src/ann/evaluate.py` |
| A4 | Imbalance strategy was chosen by validation **F1** while the model was chosen by validation **accuracy** — two different, potentially contradictory criteria | `src/ann/experiments.py` |
| A5 | Metadata omitted the decision threshold, the selection criterion, the accuracy-leader comparison, and an explicit preprocessing reference | `models/ann/training_config.json` |
| R1 | Window sizes 6 / 48 / 144 were evaluated on **different test targets** (894 / 852 / 756 samples), so their MAE values were not strictly comparable | `src/rnn/experiments.py::run_window_experiments` |
| R2 | MAE scale was implicit: a normalised MAE could be read as degrees Celsius | `results/rnn/*.csv`, documentation |
| R3 | RNN metadata did not record the training configuration or the Celsius MAE per model | `models/rnn/rnn_config.json` |
| D1 | The documentation's ANN table contained **training times that differ from the CSV** (e.g. 37.82 s vs 47.07 s for SMALL/0.01) while claiming to be its verbatim content | `docs/TECHNICAL_DOCUMENTATION.md` §7 |
| D2 | Result tables were hand-copied from experiment outputs, so they could silently drift | documentation |
| T1 | Tests covered shapes/serialisation but not selection criteria, threshold sourcing, common-target alignment or table/metadata consistency | `tests/` |

---

## 2. Root cause of each problem

- **A1, A4** — the pipeline was organised as "run everything, then choose",
  with a single `run_experiment` path that always computed test metrics. There
  was no explicit development/final-evaluation boundary, and the imbalance
  study had its own selection rule that was never reconciled with the model
  grid.
- **A2** — the ranking keys were the conventional defaults
  (`val_accuracy`, `val_loss`, `n_parameters`). Accuracy is the standard
  default for balanced classification but is the wrong objective for a
  3.39 % positive class.
- **A3** — `binary_metrics` accepted a `threshold` argument, but every caller
  used its 0.5 default; no code ever produced a threshold from validation
  predictions, and none persisted it.
- **A5, R3** — metadata was written ad hoc at the end of evaluation, so it
  recorded what happened to be convenient rather than everything required to
  reuse the artifact.
- **R1** — `fenetrer` was applied independently inside each split. That is
  chronologically safe, but it makes the number of test predictions depend on
  the window size, so MAE was compared across different target timestamps.
- **R2** — `test_mae` stored the normalised value while the Celsius conversion
  existed only as a derived column with no explicit scale label.
- **D1, D2** — tables were typed into Markdown by hand after reading the CSVs;
  training time is wall-clock and changed between the pipeline run and the
  notebook run, and the copied values were never refreshed.
- **T1** — the suite asserted behaviour (shapes, ranges, serialisation) but not
  the *policy* (what data may influence a decision).

---

## 3. Files modified

| File | Change |
|---|---|
| `config.yaml` | added `ann.selection` (primary metric + tie-breakers + rationale) and `ann.threshold` (objective, search range); added `rnn.common_target_evaluation` |
| `src/ann/threshold.py` | **new** — validation-only threshold search with documented tie-breaking |
| `src/ann/experiments.py` | grid defaults to `calculate_test=False`; selection now validation-F1 first and returns the accuracy-leader; imbalance and model selection share one criterion; table formatting adapts to the development columns |
| `src/ann/train.py` | keeps validation probabilities in memory for threshold selection; `test_metrics` no longer written as a nested CSV column |
| `src/ann/evaluate.py` | selects the threshold on validation, evaluates test **once**, saves the threshold trace, writes complete metadata (feature order, preprocessing, selection, threshold, both metric sets) |
| `scripts/run_ann_pipeline.py`, `scripts/finalize_ann.py` | explicit Phase 1 / Phase 2 output and selection reporting |
| `src/preprocessing/rnn_preprocessing.py` | added `test_split_bounds`, `common_target_indices`, `common_test_windows`, `build_common_target_data` |
| `src/rnn/experiments.py` | labelled `mae_scale`; per-model metadata (architecture, window, epochs, normalised + Celsius MAE); **new** `run_common_target_window_experiments` |
| `src/evaluation/plots.py` | probability-distribution threshold label now reflects the actual threshold |
| `scripts/run_rnn_pipeline.py` | runs the prescribed window experiment **and** the common-target analysis |
| `scripts/generate_docs.py` | **new** — regenerates every results table from artifacts and writes the provenance manifest |
| `scripts/verify_artifacts.py` | verifies the recorded threshold, metadata completeness, Celsius MAE and all common-target models |
| `scripts/build_notebooks.py` | notebooks updated for the two-phase workflow and the common-target analysis |
| `tests/test_ann_selection.py`, `tests/test_rnn_common.py`, `tests/test_results_consistency.py` | **new** — 24 additional tests for the corrected policies |
| `docs/TECHNICAL_DOCUMENTATION.md` | selection protocol, threshold protocol, test isolation, common-target analysis, provenance section; result tables now autogenerated |
| `README.md`, `docs/IMPLEMENTATION_STATUS.md` | corrected methodology, results and commands |
| `results/ann/historical/*`, `results/rnn/historical/*` | archived pre-correction outputs, labelled as historical |

No file was renamed or deleted; existing models and artifact names are
preserved.

---

## 4. Methodological corrections implemented

### 4.1 Two-phase ANN workflow (test isolation)

- **Phase 1 (development):** imbalance study, nine trainings, validation
  comparison, model selection and threshold selection. `calculate_test=False`;
  the resulting `results/ann/ann_experiments.csv` has **no `test_*` column**.
- **Phase 2 (final evaluation):** retrain the selected configuration, apply the
  frozen threshold, evaluate the test split once, produce figures and persist
  artifacts.

The earlier exploratory table that contained test metrics for all nine
candidates is retained at
`results/ann/historical/ann_experiments_exploratory_test_metrics.csv` and is
explicitly excluded from the corrected selection.

### 4.2 Validation-F1 selection with a transparent comparison

Criterion (`config.yaml → ann.selection`): **validation F1 of the failure
class (desc)**, then validation recall, then validation accuracy, then lowest
validation loss, then fewest parameters. The accuracy-leading configuration is
always computed and stored alongside.

Why: the constant "no failure" prediction already scores 96.6 % accuracy, so
accuracy rewards models that miss most failures. Recall alone would accept
unlimited false alarms. F1 bounds both errors without inventing a monetary
cost ratio; recall is the secondary key because an undetected failure is
operationally worse than an unnecessary inspection. Neither accuracy nor F1
*alone* is claimed to be universally optimal — the trade-off is reported, not
hidden.

### 4.3 Validation-based threshold optimisation

91 candidate thresholds in [0.05, 0.95] (step 0.01, 0.5 included) are applied
to the **validation** probabilities; the one maximising validation F1 is kept
(ties: recall, accuracy, proximity to 0.5). The trace is
`results/ann/threshold_optimization.csv`; the value is stored in
`models/ann/training_config.json` and
`results/ann/final_evaluation.json`, and reused by inference, the
demonstration, the figures and `scripts/verify_artifacts.py`. Test labels are
never passed to the optimiser.

### 4.4 Consistent imbalance policy

The imbalance study and the model grid now share the same primary criterion
(validation F1). Resampling remains training-only, class weights are computed
from training labels only, and the before/after distributions of all three
splits are recorded in `results/ann/imbalance_strategy.json` (train
6,763 / 237; validation and test untouched at their 3.4 % failure rate).
SMOTE was **not** added: no methodological need was demonstrated, and the
existing comparison already answers the question.

### 4.5 Common-target RNN evaluation (additional analysis)

The prescribed `fenetrer` behaviour is untouched: windows are still built
inside each split, so the required experiment still yields 894 / 852 / 756 test
predictions for windows 6 / 48 / 144. On top of it, every window size is
additionally scored on the **same 756 target timestamps** (indices 5244–5999):
a target `t` is usable when `t − window ≥ test_start`, so the common set is
`test_start + max(window) ≤ t < N`. Inputs therefore never cross the
validation/test boundary and never contain future observations; only the set of
scored targets is made common. The analysis is labelled "additional fairness
analysis" everywhere and does not replace the prescribed table.

### 4.6 Explicit MAE scales

Normalised MAE (training-set standard deviations) and Celsius MAE
(`MAE_norm × sigma`, sigma = 4.4029 °C) are separate columns, both computed on
the same samples, with a `mae_scale` label in every CSV and a `mae_unit` entry
in the JSON metadata. No normalised value is ever called a temperature.

### 4.7 Generated documentation and provenance

`scripts/generate_docs.py` writes every results table between `AUTOGEN`
markers from the CSV/JSON artifacts, and writes
`results/experiment_manifest.json` (seed, full configuration, software
versions, artifact paths, historical files). Hand-copied tables are gone, so a
documentation value cannot diverge from its source file.

---

## 5. ANN results before and after correction

The selected configuration did not change; the operating point did.

| Item | Before (archived exploratory run) | After (corrected run) |
|---|---|---|
| Selection rule | validation accuracy | validation F1 (then recall, accuracy, loss, params) |
| Selected model | MEDIUM, lr 0.01, 2,689 params | MEDIUM, lr 0.01, 2,689 params |
| Test metrics computed for candidates | yes, all 9 | no — validation only |
| Decision threshold | 0.5 (fixed) | 0.33 (validation F1) |
| Test accuracy | 0.9767 | 0.9760 |
| Test precision (failure) | 0.8333 | 0.7419 |
| Test recall (failure) | 0.3922 | **0.4510** |
| Test F1 (failure) | 0.5333 | **0.5610** |
| Test ROC-AUC | 0.9665 | 0.9665 |
| Test confusion matrix | tn 1445, fp 4, fn 31, tp 20 | tn 1441, fp 8, fn 28, tp 23 |

The corrected run also reports the same model at 0.5
(`results/ann/final_evaluation.json → test_metrics_at_0_5`): accuracy 0.9767,
precision 0.8333, recall 0.3922, F1 0.5333 — **identical to the archived
pre-correction values**, which confirms that the improvement comes from the
validation-selected threshold, not from training noise.

Validation operating points of the selected model:

| Threshold | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| 0.33 (selected) | 0.7391 | 0.6667 | 0.7010 | 0.9807 |
| 0.50 | 0.7895 | 0.5882 | 0.6742 | 0.9807 |

---

## 6. ANN validation comparison table (Phase 1, no test access)

Source: `results/ann/tables/ann_experiment_summary.csv` (generated).

| Architecture | LR | Params | Train acc. | Val acc. | Val P(1) | Val R(1) | Val F1(1) | Val ROC-AUC | Val loss | Epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SMALL | 0.01 | 161 | 0.9826 | 0.9780 | 0.7368 | 0.5490 | 0.6292 | 0.9693 | 0.0716 | 109 |
| SMALL | 0.001 | 161 | 0.9837 | 0.9760 | 0.6829 | 0.5490 | 0.6087 | 0.9737 | 0.0611 | 250 |
| SMALL | 0.0001 | 161 | 0.9754 | 0.9700 | 0.6250 | 0.2941 | 0.4000 | 0.9250 | 0.0941 | 300 |
| MEDIUM | 0.01 | 2,689 | 0.9843 | 0.9807 | 0.7895 | 0.5882 | **0.6742** | 0.9744 | 0.0656 | 40 |
| MEDIUM | 0.001 | 2,689 | 0.9900 | 0.9773 | 0.6809 | 0.6275 | 0.6531 | 0.9763 | 0.0643 | 119 |
| MEDIUM | 0.0001 | 2,689 | 0.9869 | 0.9800 | 0.7692 | 0.5882 | 0.6667 | 0.9666 | 0.0646 | 300 |
| LARGE | 0.01 | 11,521 | 0.9840 | 0.9787 | 0.9524 | 0.3922 | 0.5556 | 0.9790 | 0.0521 | 51 |
| LARGE | 0.001 | 11,521 | 0.9839 | 0.9747 | 0.6667 | 0.5098 | 0.5778 | 0.9637 | 0.0729 | 27 |
| LARGE | 0.0001 | 11,521 | 0.9909 | 0.9787 | 0.7021 | 0.6471 | 0.6735 | 0.9768 | 0.0613 | 160 |

Validation accuracy spans only 0.9700–0.9807 over a 70× capacity range, while
validation F1 spans 0.4000–0.6742 — evidence that accuracy hides real
differences between configurations.

---

## 7. Final ANN model-selection rationale

- Primary key: validation F1 = **0.6742** (MEDIUM, lr 0.01, 2,689 params,
  strategy `none`, 40 epochs).
- The accuracy-leading configuration is the **same** configuration
  (val accuracy 0.9807). On this particular grid the two rules coincide; the
  rule is nevertheless explicit and recorded, and it is the rule that would
  govern a future grid where they diverge. This is reported as a finding, not
  as a reason to keep accuracy as the criterion.
- Alternative candidates illustrate the trade-off: LARGE/0.01 has the best
  validation ROC-AUC (0.9790) and excellent precision (0.9524) but collapses
  to 0.3922 recall (F1 0.5556). Selecting on accuracy or AUC alone would have
  preferred it.
- Test data played no part: `results/ann/ann_experiments.csv` contains no test
  column, and `selected_model.json` records
  `test_set_used_for_selection: false` in the metadata.

---

## 8. Selected classification threshold and how it was determined

- **Threshold = 0.33.**
- Candidates: 91 values in [0.05, 0.95], step 0.01, 0.5 included.
- Data: the selected model's **validation** probabilities (1,500 samples,
  51 failures); the objective is validation F1 of the failure class, with
  recall, accuracy and proximity to 0.5 as tie-breakers.
- Result: validation F1 0.6742 → **0.7010**, recall 0.5882 → **0.6667**,
  precision 0.7895 → 0.7391, accuracy unchanged at 0.9807.
- Stored in `results/ann/threshold_optimization.{csv,json}`,
  `models/ann/training_config.json` (`decision_threshold`,
  `threshold_selection.test_set_used = false`) and
  `results/ann/final_evaluation.json`.
- Applied consistently to the test evaluation, the demonstration, the
  confusion-matrix figure and the artifact verification.

---

## 9. Final ANN test metrics (single evaluation, threshold 0.33)

| Metric | Value |
|---|---:|
| Accuracy | 0.9760 |
| Precision (failure) | 0.7419 |
| Recall (failure) | 0.4510 |
| F1 (failure) | 0.5610 |
| ROC-AUC | 0.9665 |
| Confusion matrix | tn 1441, fp 8, fn 28, tp 23 |

At 0.5 (comparability only): accuracy 0.9767, precision 0.8333, recall 0.3922,
F1 0.5333, tn 1445, fp 4, fn 31, tp 20.

Reading: the threshold shift converts 4 false alarms into 3 additional
detected failures and 4 fewer missed failures on the same model. Recall and F1
improve; accuracy is essentially unchanged because failures are rare, which is
precisely why accuracy was a poor selection signal.

---

## 10. RNN original and common-target comparison

Prescribed experiment (`results/rnn/window_experiments.csv`) — independent
windows inside each split, different numbers of test targets:

| Window | Test targets | Naive | MLP | LSTM |
|---:|---:|---:|---:|---:|
| 6 | 894 | 0.16323 | 0.14649 | 0.14659 |
| 48 | 852 | 0.16498 | 0.12921 | **0.11869** |
| 144 | 756 | 0.16536 | 0.14341 | 0.12125 |

Additional common-target analysis
(`results/rnn/common_target_window_experiments.csv`) — identical 756 targets
(indices 5244–5999) for every window:

| Window | Common targets | Naive | MLP | LSTM |
|---:|---:|---:|---:|---:|
| 6 | 756 | 0.16536 | 0.14796 | 0.14757 |
| 48 | 756 | 0.16536 | 0.13022 | **0.11957** |
| 144 | 756 | 0.16536 | 0.14341 | 0.12125 |

The naive baseline is identical across windows in the common-target table
(0.16536), as it must be: persistence does not depend on the window length.
That is a direct check that the common target set is genuinely the same. The
ranking of configurations is unchanged, so the "8-hour window is best"
conclusion does not depend on which test samples each window happened to
reach. The 144-window MAE is identical in both tables because 756 targets is
exactly the number window 144 reaches on its own.

---

## 11. Normalised MAE and Celsius MAE

Normalisation uses training statistics only: mu = 22.0530 °C, sigma = 4.4029 °C.
`MAE(°C) = MAE(normalised) × sigma`.

| Model (window 48) | MAE normalised | MAE °C |
|---|---:|---:|
| Naive | 0.16498 | 0.7264 |
| MLP | 0.12921 | 0.5689 |
| SimpleRNN | 0.12608 | 0.5551 |
| LSTM | 0.11869 | 0.5226 |

Every CSV carries a `mae_scale = "normalized (training-set standard
deviations)"` column; every JSON carries `mae_unit` and per-model
`test_mae_normalized` / `test_mae_celsius`. The documentation labels both
scales explicitly.

---

## 12. Updated automated test results

`pytest tests -q` → **80 passed** in 44.5 s (`results/TEST_RESULTS.txt`).

New coverage added by this correction:

| Area | Tests |
|---|---|
| ANN selection | validation-F1 selection beats an accuracy-leading / low-recall model; recall then parameter-count tie-breaks; accuracy-leader reported |
| Threshold | candidate grid contains 0.5 and is monotone; optimisation maximises validation F1 on a hand-checkable case; deterministic; development experiments expose no test metric |
| Leakage policy | oversampling/class weights receive training labels only; validation/test arrays unchanged; threshold metadata `test_set_used = false` |
| Feature order | saved `features.json` equals the fitted preprocessor output order |
| RNN common targets | common start inside the test split; window-independent sample count; identical targets for all windows; only past observations in every input; train/validation untouched; chronology preserved |
| Inverse normalisation | inverse transform returns Celsius; Celsius MAE = normalised MAE × sigma |
| Consistency | summary table equals source experiments; selection metadata equals final evaluation; RNN tables carry both scales; documentation tables match the CSV and the manifest exists |

Existing tests were kept unchanged; two originally incorrect assumptions were
already fixed in the previous stage and were not weakened.

---

## 13. Artifact verification results

`python scripts/verify_artifacts.py` → **ALL ARTIFACTS VERIFIED**
(`results/ARTIFACT_VERIFICATION.txt`, exit 0).

- ANN: reloaded model + preprocessor reproduce test accuracy 0.976000,
  precision 0.741935, recall 0.450980, F1 0.560976, ROC-AUC 0.966495 with delta
  0.00e+00 at the recorded threshold 0.33; metadata contains selection,
  threshold, feature order, preprocessing, strategy and seed.
- RNN: reloaded MLP / SimpleRNN / LSTM reproduce 0.129206 / 0.126076 /
  0.118691 (max delta 3.0e-09); normalisation and Celsius MAE match.
- Common-target: all six reloaded models reproduce their MAE (max delta
  7.5e-09).

---

## 14. Known limitations and unfinished work

1. **The two selection rules coincide on this grid.** Validation F1 and
   validation accuracy both pick MEDIUM/lr 0.01. The explicit F1 rule is still
   the correct policy and is now recorded, but this dataset does not
   demonstrate a divergence between the two rules; a different grid could.
2. **Single seed.** Every configuration is trained once with seed 42. Metrics
   are deterministic across reruns of the same seed, but no across-seed
   variance or confidence interval is estimated.
3. **Threshold objective is not cost-weighted.** Validation F1 was used because
   no false-alarm / missed-failure cost ratio was provided. A deployment would
   replace it with the plant's expected cost per error type.
4. **Common-target analysis discards 96 early test targets** (the ones the
   144-window cannot reach without leaving the test split). This is deliberate:
   chronology is never sacrificed for equal sample counts.
5. **Selected-model retraining time varies with machine load.** The same
   deterministic configuration was retrained several times during this audit
   and took 16.7 s, 20.97 s and 70.03 s depending on contention, while every
   metric and the selected threshold (0.33) stayed identical. Timing is an
   environment measurement, not a model property; the documentation now
   generates it from the artifact rather than copying it by hand.
6. **Notebooks were re-executed after the corrections**, but they are
   presentation layers only; the authoritative outputs are the CSVs/JSONs.
7. **No multi-seed bootstrapping, no calibration analysis (Brier/reliability),
   no per-failure-mode breakdown.** These would be the next methodological
   steps.

---

## Execution summary

**What was corrected?**

- Development and final evaluation separated; the nine candidates are no longer
  scored on test.
- Operational selection moved from validation accuracy to validation F1, with
  the accuracy-leader reported for comparison.
- Decision threshold selected on validation predictions only (0.33) and stored
  in metadata.
- Imbalance study and model selection now share one criterion; training-only
  resampling/weights re-verified.
- RNN window sizes additionally compared on identical test targets while the
  prescribed experiment is preserved.
- Normalised and Celsius MAE labelled explicitly everywhere.
- Documentation tables generated from artifacts; provisioning manifest added;
  stale hand-copied training times removed.
- Metadata completeness and artifact verification extended.

**What was preserved?**

- The professor's generator, 6,000 samples, 10-minute sampling, chronological
  70/15/15 split, training-only normalisation, `fenetrer`, naive baseline,
  MLP/SimpleRNN/LSTM, Adam/MSE/MAE, 15 epochs, batch 64.
- The three ANN architectures, three learning rates, nine experiments, the
  validation-accuracy-vs-parameters comparison and the imbalance comparison.
- All model artifacts, file names and result paths.

**Which experiments were actually executed?**

- ANN: imbalance study (3 runs), the 9-experiment development grid, and the
  final evaluation of the selected model (Phase 2), on 2026-12-07.
- RNN: series generation, naive + MLP + SimpleRNN + LSTM at window 48, the
  prescribed window grid (6/48/144 × MLP/LSTM), and the common-target analysis
  (6 additional trainings), on 2026-12-07.
- Documentation tables regenerated from those artifacts; six notebooks
  re-executed afterwards.

**Which tests passed / failed?**

- 80 passed, 0 failed, 0 skipped.
- Artifact verification: all checks passed, exit 0.

**Which tasks remain incomplete?**

- Multi-seed variance estimation, cost-weighted threshold selection and
  calibration analysis were not implemented (no methodological basis in the
  brief, and no cost data). Nothing else from the audit scope is outstanding.

**Is the project scientifically consistent and ready for academic evaluation?**

The ANN and RNN experiments are reproducible, evaluated on data that was not
used for selection, reported in explicit units, and their documentation is
generated from the same artifacts the tests check. The remaining weaknesses are
stated above rather than hidden; within the scope of the assignment the project
is scientifically consistent and ready for evaluation.

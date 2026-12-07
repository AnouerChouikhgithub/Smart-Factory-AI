# Methodology — decisions and their justification

This document explains **why** the pipeline is built the way it is. The
implementation detail lives in [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md);
the measured numbers live in [`EXPERIMENTAL_RESULTS.md`](EXPERIMENTAL_RESULTS.md).
Every setting mentioned here is read from `config.yaml`, so the code and this
text cannot disagree about a hyperparameter.

---

## 1. ANN — predictive maintenance

### 1.1 Why AI4I 2020

The assignment asks for a classification dataset with a clear target. AI4I 2020
is a real, public, citable dataset from the UCI repository (ID 601) that models
exactly the industrial scenario the project describes: five physical sensor
readings plus a product-quality `Type`, and a binary `Machine failure` label.
It is small enough to train in minutes on a CPU, large enough (10,000 rows) for a
70/15/15 split, and it has the imbalance that makes the problem realistic.

### 1.2 Why some columns are excluded

Three groups of columns are removed before any model sees the data:

| Column(s) | Reason |
|---|---|
| `UDI`, `Product ID` | identifiers; they carry no physical meaning and would let a model memorise rows |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | per-failure-mode indicator labels; they state *whether and why* a failure occurred, i.e. they are the target in disguise |
| `Machine failure` | the target |

Keeping the failure-mode columns would produce an excellent score and a useless
model: at inference time nobody knows the failure mode before the failure. The
exclusion is enforced twice — in `config.yaml` (`ann.excluded_columns`) and by a
check in `select_features` that raises if a configured feature is also excluded.

### 1.3 Why the split is stratified

With 339 failures in 10,000 rows, an unstratified split can leave a validation
or test set with noticeably fewer positives, which makes the rare-class metrics
noisy and unstable between runs. Stratification keeps the failure rate at about
3.4 % in all three sets (51 failures in each of validation and test), so a
comparison between configurations is not confounded by split luck. The split is
done in two stages (70/30, then 50/50 of the remainder) to reach exactly
70/15/15.

### 1.4 Why preprocessing is fitted on the training split only

`StandardScaler` and `OneHotEncoder` estimate parameters from data. If they were
fitted on the full dataset, information from validation and test (their means,
their standard deviations, their category frequencies) would leak into training.
The pipeline therefore fits on `train` and only transforms `val`/`test`, and a
test asserts that the stored scaler means equal the training means rather than
the dataset means.

### 1.5 Why the imbalance study exists, and why augmentation was not applied

The assignment requires justifying augmentation when the dataset is imbalanced.
"We think it is imbalanced" is not a justification, and "we applied SMOTE"
without evidence is not a decision. Three strategies are therefore trained
under identical settings and compared on the same criterion used for model
selection:

- `none` — plain cross-entropy;
- `class_weight` — balanced class weights computed from training labels;
- `random_oversampling` — minority rows duplicated in the training split only.

On validation F1, `none` wins (0.6531 vs 0.6190 and 0.5797). Resampling raises
recall but drops precision hard, and F1 — which penalises both errors — prefers
the plain model. **Augmentation is therefore not applied, and that is a measured
decision, not an omission.** The before/after distributions are still recorded
and plotted (`results/ann/figures/07_oversampling_before_after.png`), because
the comparison itself is the required evidence. Validation and test are never
resampled.

### 1.6 Why the selection metric is validation F1, not accuracy

At a 3.39 % positive rate, predicting "no failure" for every row scores 96.6 %.
Accuracy therefore rewards a model that misses almost every failure, and it
treats a missed failure and a false alarm as equally wrong — which they are not
in a factory.

F1 of the failure class is used because it is the harmonic mean of precision and
recall, so it cannot be maximised by predicting nothing (recall collapses) or by
alarming constantly (precision collapses). Recall is the first tie-breaker:
at equal F1, catching more failures is preferable. Accuracy, validation loss and
parameter count break any remaining ties.

Maximising recall alone was rejected: it accepts unlimited false alarms, and the
cost of an inspection is not zero. A cost-weighted objective would be better
still, but no plant-specific cost ratio was available, and inventing one would
have been arbitrary.

The selection is made on **validation data only**. The accuracy-leading model is
always computed and stored next to the selected one, so the two rules can be
compared and the choice is auditable rather than hidden. On this grid both rules
happen to pick the same configuration; that is reported as a finding.

### 1.7 Why the threshold is tuned, and why on validation

A sigmoid output is a probability, not a decision. 0.5 is a convention that
assumes equal error costs and a balanced prior; neither holds here. The
threshold is therefore chosen by scanning 91 candidates in [0.05, 0.95] and
maximising validation F1, with ties broken by recall, accuracy and proximity to
0.5.

Two properties matter:

- **Only validation probabilities are passed to the optimiser.** The test labels
  are not involved, so the threshold is not fitted to the set it will be
  reported on.
- **The selected value is persisted** (`models/ann/training_config.json`,
  `results/ann/threshold_optimization.json`) and reused by the demonstration,
  the figures and `scripts/verify_artifacts.py`. Inference and evaluation
  therefore cannot drift apart.

### 1.8 Why there are two phases

| Phase | May read test? | What happens |
|---|---|---|
| 1 — Development | no | imbalance study, 9 trainings, validation comparison, model selection, threshold selection |
| 2 — Final evaluation | yes, once | retrain the selected configuration, apply the frozen threshold, evaluate test, produce figures, persist artifacts |

Any test-based decision made during Phase 1 would make the Phase 2 number
optimistic. The separation is enforced by a default (`calculate_test=False` in
the grid and in `run_experiment`), by the absence of `test_*` columns in
`results/ann/ann_experiments.csv`, and by tests that fail if a development
experiment exposes a test metric. The earlier exploratory table that *did*
score all nine candidates on test is archived under `results/ann/historical/`
and was not used for any corrected decision.

---

## 2. RNN — temperature forecasting

### 2.1 Why the generator is reproduced verbatim

The assignment prescribes the data-generating formula, the seed (42) and the
number of samples (6,000). Any change — a different seed, a rescaled amplitude,
a filtered series — would make the comparison with the expected result
meaningless. The formula is implemented exactly as given, and a test re-derives
the series from the literal expression and asserts exact equality, so the
implementation cannot silently drift.

### 2.2 Why the split is chronological

The series is a time sequence. Shuffling before splitting would put future
observations in the training set and past ones in the test set, letting the
model interpolate between points it has "already seen" — a textbook temporal
leak. The split is therefore `[:4200]`, `[4200:5100]`, `[5100:]`, exactly as the
assignment slices it, with no shuffling anywhere.

### 2.3 Why normalisation uses training statistics only

The same leakage argument applies to the scaler. `mu` and `sigma` are computed
on the 4,200 training points only and applied unchanged to validation and test.
The resulting sigma (4.4029 °C) is the factor used to convert a normalised MAE
into degrees Celsius.

### 2.4 Why windows are built inside each split

`fenetrer` creates `X[i] = s[i:i+48]` and `y[i] = s[i+48]`. If it were applied
to the concatenated series and then sliced, some training windows would include
validation points and some test targets would be predicted from validation
history. Building windows independently inside each split prevents both. The
price is that each split loses `fenetre` samples (4,152 / 852 / 852 at window
48) — a deliberate trade of ~1 % of the data for a strict no-leakage guarantee.

### 2.5 Why the naive baseline is mandatory

A forecasting metric is meaningless without a reference. Persistence ("the next
value equals the last one") is free and, for a smooth daily cycle with 0.6 °C
noise, already strong. Reporting the networks next to it shows whether the
learned models add anything: here all three do, but the margin is modest, and
saying so is more honest than reporting MAE alone.

### 2.6 Why MAE is reported in two units

MAE is computed in normalised units, the space the models are trained in. That
number is **not** a temperature: calling 0.1187 "0.1187 °C" would understate the
error by a factor of 4.4. Every table therefore carries both columns, every CSV
carries a `mae_scale` label, and the JSON metadata carries `mae_unit`.

### 2.7 Why there is a second, common-target experiment

The prescribed `fenetrer` gives a different number of test predictions per
window (900 − window: 894 / 852 / 756). That is chronologically valid, but it
means the three MAE values are averages over different target timestamps, so
they are not strictly comparable. The additional analysis scores every window
on the **same 756 targets** (those the longest window can reach while its whole
input stays inside the test split: `test_start + 144 ≤ t < N`).

Chronology is never sacrificed to achieve this: the common set is obtained by
dropping the 96 earliest test targets, not by letting windows cross the
validation boundary. The prescribed experiment remains the reference result;
the common-target analysis is supplementary, and it is labelled that way
everywhere.

### 2.8 Why only MLP and LSTM are varied by window

The assignment asks for window 6 and 144 to be run for the MLP and the LSTM.
SimpleRNN is compared at the default window only, which is what was asked for.
Adding it everywhere would create results nobody requested.

---

## 3. Cross-cutting decisions

### 3.1 One implementation, two presentation layers

Notebooks contain no training logic: they import `src/` modules and display
results. Consequently a figure in a notebook is the same experiment the
command-line pipeline runs, and there is exactly one place where an experiment
can be changed.

### 3.2 Generated documentation

Result tables are inserted into the documentation by `scripts/generate_docs.py`
between `AUTOGEN` markers, reading the CSV/JSON artifacts. Hand-copied tables
drift — the audit found a training time in the text that no longer matched the
CSV — so the text is now a rendering of the artifacts, and a test checks it.

### 3.3 Determinism

Python, NumPy and TensorFlow seeds are set before every model build, and
`enable_op_determinism` is enabled. Re-running a configuration reproduces its
metrics exactly. Wall-clock training time is the one value that varies with
machine load; it is reported as an environment measurement, not a model
property. Across-seed variance is **not** measured — see
[`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

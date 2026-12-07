# RNN — Temperature Forecasting Module

One-step-ahead forecasting of the professor's synthetic IoT temperature series.
Reasoning: [`METHODOLOGY.md`](METHODOLOGY.md) §2. Full reference:
[`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §10–§13. Numbers are
read from `results/rnn/*` and `models/rnn/rnn_config.json`.

---

## 1. Pipeline

```
generate_series()               6,000 points, seed 42, 10-minute sampling
   │  chronological_split       4200 / 900 / 900 — no shuffling
   │  fit_normalization         mu, sigma from TRAIN only (22.0530 / 4.4029)
   │  fenetrer                  windows of 48 → next value
   ▼
X_train (4152,48,1)   X_val (852,48,1)   X_test (852,48,1)
   │
   ├── naive baseline           next = last observed
   ├── MLP / SimpleRNN / LSTM   15 epochs, batch 64, Adam, MSE, MAE
   └── window grid 6 / 48 / 144 + common-target analysis
```

Commands: `scripts/run_rnn_pipeline.py`.

---

## 2. `fenetrer` — the completed function

The assignment leaves two lines to fill in; both are implemented in
`src/preprocessing/rnn_preprocessing.py`:

```python
for i in range(len(s) - fenetre):
    X.append(s[i : i + fenetre])   # the 48 previous measurements
    y.append(s[i + fenetre])       # the next one
return np.array(X, dtype="float32")[..., np.newaxis], np.array(y, dtype="float32")
```

`X` is `(samples, 48, 1)`, `y` is `(samples,)`. The 48 measurements span 8 hours;
the horizon is one step (10 minutes). A test checks the function's indexing
explicitly on a synthetic ramp, including the one-step horizon and the
short-series error.

---

## 3. Models

Exactly as prescribed (`src/rnn/models.py`):

| Model | Architecture | Parameters (window 48) |
|---|---|---:|
| Naive | `ŷ[t+1] = y[t]` | 0 |
| MLP | Input(48,1) → Flatten → Dense(64, ReLU) → Dense(1) | 3,201 |
| SimpleRNN | Input(48,1) → SimpleRNN(32) → Dense(1) | 1,121 |
| LSTM | Input(48,1) → LSTM(32) → Dense(1) | 4,385 |

The output layer is **linear** — this is regression, not classification.
Compiled with `adam`, `mse` loss, `mae` metric, 15 epochs, batch 64, validation
data supplied to `fit`. Printed with `model.summary()` in
`notebooks/05_RNN_Training.ipynb` §2.

---

## 4. Results — window 48

| Model | Parameters | Test MAE (normalised) | Test MAE (°C) |
|---|---:|---:|---:|
| Naive | — | 0.16498 | 0.7264 |
| MLP | 3,201 | 0.12921 | 0.5689 |
| SimpleRNN | 1,121 | 0.12608 | 0.5551 |
| LSTM | 4,385 | **0.11869** | **0.5226** |

All three networks beat persistence. The LSTM is best; the SimpleRNN reaches
almost the same error with roughly a quarter of the LSTM's parameters. The
absolute gains are modest because the generator's noise (0.6 °C) is small
relative to the daily amplitude — the naive baseline is already a strong
predictor.

Source: `results/rnn/model_comparison.csv` (+ `.json` with per-epoch histories).
Figures: `06_model_comparison.png`, `07_error_distributions.png`,
`03_training_curves_*.png`, `04_actual_vs_predicted_*.png` (plotted in °C after
inverse normalisation).

---

## 5. Metric scales

MAE is computed in **normalised** units (training-set standard deviations) and
converted to Celsius with the training sigma:

```
MAE(°C) = MAE(normalised) × 4.4029
```

Every CSV carries `mae_scale = "normalized (training-set standard deviations)"`;
`models/rnn/rnn_config.json` carries `mae_unit` plus per-model
`test_mae_normalized` and `test_mae_celsius`. No normalised value is described as
a temperature anywhere in the documentation. A test asserts the conversion holds
to 1e-6 for every row.

---

## 6. Window-size experiments (6 / 48 / 144)

### 6.1 Prescribed evaluation

MLP and LSTM retrained for each window; split, normalisation and training
settings unchanged. Windows are built inside each split, so the number of test
predictions depends on the window (900 − window).

| Window | History | Test targets | Naive | MLP | LSTM |
|---:|---:|---:|---:|---:|---:|
| 6 | 1 h | 894 | 0.16323 | 0.14649 | 0.14659 |
| 48 | 8 h | 852 | 0.16498 | 0.12921 | **0.11869** |
| 144 | 24 h | 756 | 0.16536 | 0.14341 | 0.12125 |

(Test MAE, normalised. Celsius values are in
[`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) §13.1.)
Source: `results/rnn/window_experiments.csv`, figure
`05_window_experiments.png`.

Interpretation: 1 hour is too short to identify the phase of the 24-hour cycle;
24 hours covers a full cycle but dilutes the most recent, most informative
measurements and triples the MLP input size; 8 hours is the best compromise.

### 6.2 Additional common-target analysis

Because the three MAE values above average over different target timestamps, a
second analysis scores every window on the **same 756 targets**
(indices 5244–5999, i.e. `test_start + 144 ≤ t < N`). Split boundaries,
normalisation and training data are unchanged; only the scored targets are made
common.

| Window | Common targets | Naive | MLP | LSTM |
|---:|---:|---:|---:|---:|
| 6 | 756 | 0.16536 | 0.14796 | 0.14757 |
| 48 | 756 | 0.16536 | 0.13022 | **0.11957** |
| 144 | 756 | 0.16536 | 0.14341 | 0.12125 |

The naive baseline is identical across windows (0.16536) — a direct check that
the target set really is the same. The ranking is unchanged, so "window 48 is
best" does not depend on which samples each window happened to reach.

This analysis is **additional**; §6.1 remains the prescribed experiment. Source:
`results/rnn/common_target_window_experiments.csv`, figure
`09_common_target_window_experiments.png`.

---

## 7. Persisted artifacts

| Path | Content |
|---|---|
| `models/rnn/{mlp,simplernn,lstm}_w48.keras` | the three compared models |
| `models/rnn/*_w6.keras`, `*_w144.keras` | window-experiment models |
| `models/rnn/*_w{6,48,144}_commontarget.keras` | common-target models |
| `models/rnn/rnn_config.json` | window, mean/std (training only), training settings, seed, parameters, MAE in both units |
| `results/rnn/dataset_generation.json` | formula, seed, series statistics |
| `results/rnn/windowing_metadata.json` | shapes, boundaries, normalisation |
| `results/rnn/historical/` | earlier independent-target window table |

All models are reloadable; `scripts/verify_artifacts.py` reloads each one,
rebuilds the data from the formula and recomputes its MAE (max deviation
7.5e-09).

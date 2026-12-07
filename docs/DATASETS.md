# Datasets

Two datasets drive the project: one real benchmark for classification, one
synthetic series for regression. Every fact below is read from the raw files or
from the artifacts written by the pipeline (`results/ann/dataset_overview.json`,
`results/ann/cleaning_report.json`, `results/ann/splits_overview.json`,
`results/rnn/dataset_generation.json`, `results/rnn/windowing_metadata.json`).

---

## 1. ANN — AI4I 2020 Predictive Maintenance Dataset

### 1.1 Provenance

| Property | Value |
|---|---|
| Repository | UCI Machine Learning Repository, dataset ID 601 |
| Page | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| Archive | `https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip` |
| Local path | `data/raw/ai4i2020.csv` (unmodified) |
| Excel mirror checked in | `data/raw/ai4i.zip` (ignored by Git; re-downloadable) |

`src/data/load_ann_data.py::download_dataset` fetches the archive on first use
and extracts the CSV without altering it. `force=True` re-downloads.
Acquisition is therefore reproducible without committing a large binary.

**Citation.** Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*
[Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C

### 1.2 Shape and schema

10,000 rows × 14 columns. All columns as delivered:

| Column | Type | Role |
|---|---|---|
| `UDI` | integer | row identifier — excluded |
| `Product ID` | string | serial identifier — excluded |
| `Type` | string (`L`, `M`, `H`) | product quality variant — **input** (one-hot) |
| `Air temperature [K]` | float | **input** |
| `Process temperature [K]` | float | **input** |
| `Rotational speed [rpm]` | integer | **input** |
| `Torque [Nm]` | float | **input** |
| `Tool wear [min]` | integer | **input** |
| `Machine failure` | integer (0/1) | **target** |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | integer (0/1) | failure-mode labels — excluded (target leakage) |

Six raw inputs become eight network inputs after one-hot encoding `Type`
(`Type_H`, `Type_L`, `Type_M` plus the five physical variables).

### 1.3 Target distribution

| Class | Rows | Share |
|---|---:|---:|
| No failure (0) | 9,661 | 96.61 % |
| Failure (1) | 339 | 3.39 % |

This is a strongly imbalanced binary classification problem. It is the reason
accuracy is not used as the selection criterion and the reason the decision
threshold is tuned rather than fixed at 0.5.

### 1.4 Cleaning

`results/ann/cleaning_report.json`:

| Check | Result |
|---|---|
| Rows before / after | 10,000 / 10,000 |
| Missing values found | 0 |
| Duplicates removed (ignoring `UDI`) | 0 |

Cleaning is a verified no-op on this dataset. The code still implements median
imputation for numeric columns, mode imputation for `Type`, and duplicate
removal, so the pipeline is correct on dirtier input.

### 1.5 Splits

Two-stage stratified split with seed 42; membership is persisted so the exact
rows can be recovered.

| Split | Rows | Failures | Failure rate |
|---|---:|---:|---:|
| Train | 7,000 | 237 | 3.39 % |
| Validation | 1,500 | 51 | 3.40 % |
| Test | 1,500 | 51 | 3.40 % |

Files: `data/processed/ann_splits/{train,val,test}.csv` (UDI, target and the six
inputs). The test file contains 51 failures — the denominator behind
"28 of 51 failures missed".

---

## 2. RNN — synthetic IoT temperature series

### 2.1 Why synthetic

The assignment prescribes a simulated sensor: one measurement every 10 minutes
(144 per day), a daily cycle, a weekly cycle and Gaussian noise. Because the
ground truth generator is known exactly, the experiment isolates the modelling
question (does recurrence help?) from data-acquisition noise. It also means the
series is **not** a real factory measurement — see the limitations.

### 2.2 Generator (verbatim from the assignment)

```python
np.random.seed(SEED)
N = 6000
t = np.arange(N)
serie = (22
         + 6.0 * np.sin(2 * np.pi * t / 144)
         + 1.5 * np.sin(2 * np.pi * t / (144 * 7))
         + np.random.normal(0, 0.6, N))
```

| Parameter | Value |
|---|---|
| Seed | 42 |
| Samples | 6,000 |
| Sampling interval | 10 minutes |
| Base temperature | 22.0 °C |
| Daily amplitude / period | 6.0 °C / 144 samples (24 h) |
| Weekly amplitude / period | 1.5 °C / 1,008 samples (7 days) |
| Noise standard deviation | 0.6 °C |

Implementation: `src/data/temperature.py::generate_series`. A test re-derives the
series from the literal formula and asserts exact equality, so the code cannot
drift from the assignment.

Saved to `data/generated/temperature_series.csv` with columns `index`,
`timestamp_minutes`, `temperature`.

### 2.3 Series statistics

From `results/rnn/dataset_generation.json` (whole series):

| Statistic | Value |
|---|---:|
| Min | 13.1686 °C |
| Max | 31.0375 °C |
| Mean | 22.0348 °C |
| Std (population) | 4.4107 °C |

Training split only (used for normalisation): **mean 22.0530 °C, std
4.4029 °C**. The small difference from the whole-series values is expected and
is precisely why the scaler must be fitted on training data alone.

### 2.4 Chronological split and windows

| Split | Indices | Length |
|---|---|---:|
| Train | `0 – 4199` | 4,200 |
| Validation | `4200 – 5099` | 900 |
| Test | `5100 – 5999` | 900 |

Windows are built inside each split with `fenetre = 48`:

| Split | Samples |
|---|---:|
| Train | 4,152 |
| Validation | 852 |
| Test | 852 |

Source: `results/rnn/windowing_metadata.json`. At window 144 the test split
yields 756 targets; that number is the size of the common-target evaluation.

---

## 3. Data that is intentionally kept

| Path | Why it stays |
|---|---|
| `results/ann/historical/` | pre-correction exploratory results, including the table with test metrics for all nine candidates — kept for transparency, excluded from selection |
| `results/rnn/historical/` | window experiments on independent test targets, the predecessor of the prescribed table |
| `results/logs/*.log` | execution evidence for the pipelines and notebooks |
| `data/raw/ai4i2020.csv` | the unmodified source dataset |

Nothing historical is deleted, and nothing historical is used to justify a
current number.

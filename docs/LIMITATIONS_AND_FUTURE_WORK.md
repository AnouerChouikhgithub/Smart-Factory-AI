# Limitations and Future Work

Every item below is a real limitation of the current project. Where a number
looks better than the system deserves, the caveat appears next to it.

---

## 1. Scientific limitations

### 1.1 Single seed (42)

Every configuration is trained once with seed 42. Repeated runs of the same
configuration are deterministic and reproduce their metrics exactly, but
**variance across seeds is not measured**, so no confidence interval is attached
to any comparison. A 0.005 difference in validation F1 between two
configurations could plausibly be seed noise.

*Future work:* train each configuration with 5–10 seeds and report mean ± std,
or bootstrap the test set for intervals on the reported metrics.

### 1.2 ANN failure-class recall is the main weakness

The operational model detects **23 of 51 test failures (recall 0.4510)** and
misses 28. Accuracy 0.9760 is dominated by the 1,449 non-failure rows. The 0.33
threshold improves on 0.5 (recall 0.3922 → 0.4510) but does not make the model
reliable for autonomous maintenance. Any presentation of this model must state
the missed-failure count, not only the accuracy.

### 1.3 No plant-specific cost model

The threshold maximises validation F1. F1 implicitly weights a false alarm and a
missed failure equally, which is not true in a factory: an unplanned stop is
usually far more expensive than an unnecessary inspection. With real cost data
the threshold would be chosen by minimising expected cost, which would move it
below 0.33 and raise recall further at the price of more false alarms.

*Future work:* replace the F1 objective with a cost-weighted objective once a
cost ratio (per false alarm / per missed failure) is available.

### 1.4 No calibration analysis

Probabilities are used through a threshold; reliability diagrams and the Brier
score are not computed. ROC-AUC (0.9665) is threshold-free but says nothing
about whether a predicted 0.33 really means a 33 % chance of failure.

*Future work:* reliability curve, Brier score, and possibly temperature scaling
or isotonic calibration fitted on validation data.

### 1.5 No failure-mode-specific analysis

The dataset provides `TWF`, `HDF`, `PWF`, `OSF`, `RNF` labels. They are
deliberately excluded from the inputs (they would leak the target), but they are
also not used as an evaluation breakdown. The model therefore says "failure",
not "tool-wear failure". A per-mode recall analysis would be informative and
would not leak anything if computed on predictions only.

### 1.6 The selection rules coincide on this grid

Validation F1 and validation accuracy both choose MEDIUM / lr 0.01 / 2,689
parameters. The F1 rule is the correct policy and is recorded, but this dataset
does not empirically demonstrate a divergence between the two rules. The LARGE /
lr 0.01 run (best validation ROC-AUC and precision, recall 0.3922) is the
closest illustration of why accuracy/AUC alone would be the wrong criterion.

### 1.7 Feature ceiling

Validation accuracy is flat (0.9700–0.9807) across a 70× parameter range. The
six physical variables limit performance more than model capacity does; adding
depth or width does not help. Improving the ANN would require better features or
more data, not a bigger network.

### 1.8 Single operating point reported as "the" result

The test set is evaluated once, at one threshold. That is the correct protocol
for an unbiased estimate, but it means there is one test operating point and no
test-set uncertainty. The 0.5 row exists only for comparability.

### 1.9 RNN series is synthetic

The temperature series comes from the assignment's formula, not from a real
sensor. Its noise is Gaussian and stationary, with no drift, missing samples,
outliers or regime changes — all of which dominate real IoT data. The reported
MAE values therefore measure the models on an easy, clean signal and should not
be extrapolated to plant data.

### 1.10 The naive baseline is strong

Persistence reaches 0.7264 °C against 0.5226 °C for the LSTM. The relative gain
is real (≈28 %) but the absolute error reduction is modest, which is expected
when noise is 0.6 °C on a smooth daily cycle. "Beats the naive baseline" is a
weaker claim here than it would be on a noisier series.

### 1.11 Windowing boundary policy costs samples

Windows are built inside each split, so each split loses `fenetre` samples
(4,152 / 852 / 852 at window 48) and the last 48 training points never serve as
targets. This is a deliberate trade for a strict no-leakage guarantee.

### 1.12 Common-target analysis discards 96 early test targets

To score every window on identical targets, the first 96 test targets are
dropped (those the 144-window cannot reach without leaving the test split).
Chronology is never sacrificed for equal sample counts, but the common-target
MAE is computed on a slightly shorter test segment.

### 1.13 Environment is CPU-only and Windows-only

Training ran on CPU with TensorFlow 2.22 on Windows. Nothing in the code is
platform-specific, but no other platform was executed, and GPU numerics were not
compared with CPU numerics.

---

## 2. Engineering limitations

- **Dependencies are installed unpinned.** The repository no longer ships a
  `requirements.txt`; packages are installed by name, so a fresh install picks
  the current releases. Reproducibility of the recorded run relies on the
  versions in `results/experiment_manifest.json` (Python 3.14.3, TensorFlow
  2.22.0, Keras 3.16.0, scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5,
  imbalanced-learn 0.14.2).
- **Models are committed to the repository.** They are small (largest ≈ 200 KB),
  so this is acceptable, but it means binary artifacts and code share a history.
- **Notebooks are generated from `scripts/build_notebooks.py`.** Manual edits to
  an `.ipynb` are lost on rebuild; the generator is the source of truth.
- **No CI.** Tests run locally; nothing enforces them on a fresh clone.
- **The presentation is not regenerable.** The deck build, claim-verification
  and audit scripts, the design blueprint and the PDF export were removed in the
  last cleanup. The PPTX, the speaker script and the narration audio are kept as
  final deliverables, but rebuilding them from source is no longer possible
  without restoring those scripts.
- **No packaging.** The project runs from the repository root; it is not an
  installable package.

---

## 3. Is the system ready for industrial deployment?

**No.** It is an academic study on a public benchmark plus a synthetic series.
It has no plant cost model, no calibration, no multi-seed validation, no
failure-mode breakdown, and a 45 % failure-detection rate on the test set. Using
it to schedule real maintenance would require all of the future work in §1 plus
validation on the plant's own historical data.

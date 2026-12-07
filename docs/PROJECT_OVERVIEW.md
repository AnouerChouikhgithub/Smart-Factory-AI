# Project Overview — Smart Factory AI

## What this project is

Smart Factory AI is the machine-learning core of a small industrial-monitoring
prototype. It has two independent parts, each answering a different question
about a machine on a production line:

| Part | Question | Data | Task |
|---|---|---|---|
| **ANN** | *Will this machine fail?* | AI4I 2020 Predictive Maintenance (UCI, real) | Binary classification of `Machine failure` |
| **RNN** | *What will the temperature sensor read next?* | 6,000-point synthetic IoT series (professor's formula) | One-step-ahead regression |

Both parts are implemented as reproducible pipelines (`src/` + `scripts/`),
exposed through six executed notebooks, and documented from the artifacts they
produce.

## Why the project exists

Predictive maintenance is the practical case where a factory gains from machine
learning: a failure detected early turns an unplanned stop into a planned
intervention. Two things make it hard in practice, and both drive the design
here:

1. **Failures are rare.** Only 3.39 % of the AI4I rows are failures, so a model
   that never predicts a failure already scores 96.6 % accuracy. Accuracy is
   therefore close to useless as a decision criterion, and the project selects
   and thresholds its model on the failure class instead.
2. **Data are ordered in time.** A temperature sensor produces a sequence, not a
   bag of rows. A feed-forward network sees a flattened vector with no notion of
   order; a recurrent network keeps a hidden state that summarises the past. The
   RNN part exists to make that difference measurable on the same data.

## Objectives

- Build a clean, modular, reproducible ANN pipeline on a genuine public dataset.
- Handle class imbalance with evidence rather than assumption.
- Compare three network sizes and three learning rates, and justify the
  operational selection on validation data only.
- Select the decision threshold on validation predictions, then evaluate the
  test split exactly once.
- Reproduce the professor's temperature generator verbatim, keep the split
  chronological, and compare a naive baseline, an MLP, a SimpleRNN and an LSTM.
- Report every metric in explicit units, and generate documentation from the
  artifacts so the text cannot drift from the results.

## What was measured (headline)

- The nine ANN development runs all reach 0.9700–0.9807 validation accuracy over
  a 70× capacity range, which shows capacity is not the limiting factor.
  Validation F1 does differ (0.4000–0.6742), and it selects **MEDIUM,
  learning rate 0.01, 2,689 parameters** (val F1 0.6742).
- The validation-selected threshold is **0.33**. On the single final test
  evaluation it gives accuracy 0.9760, precision 0.7419, recall 0.4510 and F1
  0.5610 — **23 of 51 failures are caught, 28 are missed**. The high accuracy is
  a property of the class balance, not evidence of good failure detection.
- The RNN at an 8-hour window: naive 0.7264 °C, MLP 0.5689 °C, SimpleRNN
  0.5551 °C, LSTM 0.5226 °C. All three networks beat persistence; the naive
  baseline is strong because the generator's noise is small.
- Window 48 beats 6 and 144, both in the prescribed experiment and in the
  additional common-target analysis (identical 756 test targets).

## What this project is not

It is an academic study, not a deployable maintenance system. There is no plant
cost model, no calibration analysis, no multi-seed confidence interval, and the
RNN series is synthetic. The ANN was trained on a public benchmark, not on this
factory's history. See [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

## Reading order

1. [`DATASETS.md`](DATASETS.md) — where the data come from and what they contain.
2. [`METHODOLOGY.md`](METHODOLOGY.md) — why each decision was made.
3. [`ANN_DOCUMENTATION.md`](ANN_DOCUMENTATION.md) / [`RNN_DOCUMENTATION.md`](RNN_DOCUMENTATION.md) — the two implementations.
4. [`EXPERIMENTAL_RESULTS.md`](EXPERIMENTAL_RESULTS.md) — the measured numbers and their artifacts.
5. [`TECHNICAL_DOCUMENTATION.md`](TECHNICAL_DOCUMENTATION.md) — the full reference, with tables generated from the CSV/JSON artifacts.
6. [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — exact commands.
7. [`ACADEMIC_REQUIREMENTS_COMPLIANCE.md`](ACADEMIC_REQUIREMENTS_COMPLIANCE.md) — requirement-by-requirement matrix against `Projet_IA_Sujet (2).pdf`.
8. [`SCIENTIFIC_AUDIT_REPORT.md`](SCIENTIFIC_AUDIT_REPORT.md) — the methodological corrections applied during the audit.
9. [`FINAL_PROJECT_AUDIT.md`](FINAL_PROJECT_AUDIT.md) — the final verification and its limits.
10. [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md).

Start from [`../README.md`](../README.md) if you only want to install and run.

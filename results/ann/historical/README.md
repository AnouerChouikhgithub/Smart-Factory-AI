# Historical ANN results (pre-correction, exploratory)

These files are **archived, not current**. They were produced by the earlier
pipeline that evaluated all nine architecture × learning-rate candidates on the
test split (`calculate_test=True`) and selected the model by validation
accuracy.

They are retained only for transparency and for the before/after comparison in
`docs/SCIENTIFIC_AUDIT_REPORT.md`. **They were not used** to choose the
corrected model, the imbalance strategy or the decision threshold.

| File | Content |
|---|---|
| `ann_experiments_exploratory_test_metrics.csv` | the 9 runs with test metrics |
| `ann_experiment_summary_exploratory_test_metrics.csv` | the report table built from them |

The current, authoritative results are:

* `results/ann/ann_experiments.csv` — 9 runs, training/validation only
* `results/ann/selected_model.json` — validation-F1 selection
* `results/ann/threshold_optimization.{csv,json}` — validation-only threshold
* `results/ann/final_evaluation.json` — single final test evaluation

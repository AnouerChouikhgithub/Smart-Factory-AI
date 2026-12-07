# Final Project Audit

**Date:** 2026-12-07
**Scope:** final implementation and documentation review before presentation
planning. No presentation material, dashboard, hardware or new model was added.
**Method:** independent inspection of the source, notebooks, datasets,
artifacts, tests and Git state — not a restatement of the earlier
[`SCIENTIFIC_AUDIT_REPORT.md`](SCIENTIFIC_AUDIT_REPORT.md).

---

## 1. Verdict

**Ready for academic submission: YES, with the conditions listed in §7.**

The implementation matches the scientific audit, every reported number is
produced by an executed script and is reproduced by reloading the artifacts, the
documentation is generated from those artifacts, and the assignment's
requirements are all met (25/25 PASS). The conditions are honest reporting
requirements — chiefly that the ANN's 28 missed failures must be presented
alongside its 0.976 accuracy — plus limitations that were never in scope
(multi-seed variance, calibration, cost-weighted threshold).

---

## 2. What was verified, and how

| Claim | Verification performed | Result |
|---|---|---|
| ANN candidates never see the test split | Inspected `experiments.py` (`calculate_test=False`), grepped all call sites, read the CSV header | **Confirmed** — no `test_*` column in `results/ann/ann_experiments.csv` |
| Selection is validation F1 with documented tie-breakers | Read `_selection_order`, `select_best`, `config.yaml`; compared with `selected_model.json` | **Confirmed** — F1 → recall → accuracy → val loss → params |
| Threshold is validation-only | Read `threshold.py` (inputs, grid, objective) and `evaluate.py` (call site) | **Confirmed** — 91 candidates, validation arrays only, `test_set_used = false` |
| Threshold applied consistently | Compared `training_config.json`, `final_evaluation.json`, `validation_prediction.json`, notebook 03 output | **Confirmed** — 0.33 everywhere; demonstration and visuals use it |
| Test evaluated once, after selection | Read `final_evaluation` order of operations | **Confirmed** — retrain → threshold → single test scoring |
| RNN common targets are identical | Read `common_target_indices` / `common_test_windows`; checked the CSV | **Confirmed** — all rows 756 targets, indices 5244–5999 |
| Both MAE scales recorded | Checked every RNN CSV header, `rnn_config.json`, tests | **Confirmed** — `test_mae`, `test_mae_celsius`, `mae_scale` / `mae_unit` |
| Documentation matches artifacts | Ran `generate_docs.py`; ran the consistency test | **Confirmed** — tables regenerated, test passes |
| Headline numbers quoted in the brief | Re-read `final_evaluation.json` and `model_comparison.csv` | **Confirmed** — MEDIUM/0.01/2,689/0.33; 0.9760/0.7419/0.4510/0.5610/0.9665, cm 1441/8/28/23; RNN 0.7264/0.5689/0.5551/0.5226 °C |
| Tests pass | `pytest tests -q` | **80 passed**, 0 failed, 0 skipped |
| Artifacts reload | `verify_artifacts.py` | **ALL ARTIFACTS VERIFIED**, exit 0, max deviation 7.5e-09 |

---

## 3. Defects found in this pass and fixed

| # | Defect | Impact | Fix |
|---|---|---|---|
| 1 | `src/ann/train.py::run_experiment` defaulted to `calculate_test=True`. Notebook 02 calls it without the flag, so a "development" run silently computed test metrics. | Latent Phase-1/Phase-2 violation; no reported number was affected (the metrics were not displayed or used), but the default contradicted the documented policy. | Default changed to `False`, with a docstring explaining why. All existing call sites already passed `False`, so no result changed. |
| 2 | `TECHNICAL_DOCUMENTATION.md` §10 reported series statistics (min 12.16, max 31.84, mean 21.99 °C) that do not match the artifact it cites (`dataset_generation.json`: min 13.1686, max 31.0375, mean 22.0348, std 4.4107). | A stale hand-copied value — exactly the drift the audit was meant to eliminate. | Replaced with the artifact values and an explicit note separating whole-series stats from the training-split normalisation constants (22.0530 / 4.4029). |
| 3 | §16 listed "single seed" twice as separate limitations (items 4 and 8), while calibration was unmentioned. | Reader-facing inconsistency; a real limitation missing. | Item 8 rewritten as the missing calibration limitation. |
| 4 | Notebook 04 and 06 ended without a conclusion; the assignment-facing narrative stopped mid-flow. | Weak academic presentation. | Conclusion markdown cells added in the notebooks and in `build_notebooks.py` (so a rebuild keeps them). No code cell or stored output was altered. |

No experimental result, model or threshold was changed.

---

## 4. Requirements status

Full matrix: [`ACADEMIC_REQUIREMENTS_COMPLIANCE.md`](ACADEMIC_REQUIREMENTS_COMPLIANCE.md).

| Status | Count | Items |
|---|---:|---|
| Verified complete (PASS) | 25 | A1–A13, R1–R12 |
| Partially complete (PARTIAL) | 0 | — |
| Not implemented | 0 | — |
| Not verified | 3 | clean-venv install, full pipeline re-execution in this pass, non-Windows platform (see §6) |
| Not applicable | — | slides, dashboard, hardware |

---

## 5. Documentation assessment

Created in this pass:

- `PROJECT_OVERVIEW.md` — problem, objectives, headline results, reading order.
- `METHODOLOGY.md` — the reasoning behind every methodological decision.
- `DATASETS.md` — provenance, schema, cleaning, splits, generator, statistics.
- `ANN_DOCUMENTATION.md` — pipeline, architectures, selection, threshold, test, artifacts.
- `RNN_DOCUMENTATION.md` — generator, `fenetrer`, models, windows, common targets, artifacts.
- `EXPERIMENTAL_RESULTS.md` — artifact map + generated headline block.
- `REPRODUCIBILITY.md` — commands, executed steps, and what was not tested.
- `LIMITATIONS_AND_FUTURE_WORK.md` — scientific and engineering limitations.
- `ACADEMIC_REQUIREMENTS_COMPLIANCE.md` — 25-requirement matrix with evidence.
- `FINAL_PROJECT_AUDIT.md` — this report.

Updated: `README.md` (full entry point), `TECHNICAL_DOCUMENTATION.md` (§10
statistics, §16 limitations), `scripts/generate_docs.py` (headline block),
`scripts/build_notebooks.py` (conclusions), `notebooks/04`, `notebooks/06`.

Duplication was avoided by keeping one numeric source
(`TECHNICAL_DOCUMENTATION.md`, generated) and one artifact map
(`EXPERIMENTAL_RESULTS.md`); the other documents explain reasoning and link to
those rather than restating tables.

---

## 6. What remains not verified

Stated so that nothing here is mistaken for a tested claim:

1. **Clean-environment installation** was not re-run. The existing `.venv`
   (Python 3.14.3, TensorFlow 2.22.0) was reused. `requirements.txt` documents
   the install, but a fresh machine was not exercised in this pass.
2. **Both pipelines were not re-executed end-to-end in this pass.** The
   artifacts were verified by reloading every model and recomputing its metrics
   (`verify_artifacts.py`), and the earlier exit-0 pipeline logs are retained,
   but training was not re-run from scratch here.
3. **Only Windows was exercised.** No Linux/macOS run.
4. **Figures were not visually inspected pixel-by-pixel.** Their generating code
   and file presence were verified; the PNG contents were not reviewed image by
   image.
5. **No multi-seed variance, calibration or cost-weighted analysis** exists, as
   documented in the limitations.

---

## 7. Conditions attached to the "ready" verdict

1. Any presentation of the ANN must report **28 missed failures out of 51**, not
   only accuracy 0.9760.
2. The RNN results must be described as **synthetic-data** results, and the
   prescribed window experiment (894 / 852 / 756 targets) must be distinguished
   from the additional common-target analysis.
3. The project must not be described as deployment-ready.

With those three statements in place, nothing in the repository overstates what
was done.

---

## 8. Git and synchronization

| Item | Value |
|---|---|
| Branch | `main` |
| Prior synchronized commit | `4b8b9e1` (scientific corrections) |
| Working tree before this pass | clean, aligned with `origin/main` |
| Changes in this pass | documentation, one code default, notebook markdown, doc generator |
| Push policy | fast-forward push only, no force, no history rewrite |

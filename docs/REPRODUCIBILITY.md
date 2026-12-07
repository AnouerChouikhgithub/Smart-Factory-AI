# Reproducibility

What was executed, what it produced, and what was **not** tested. Commands are
written for Windows Git Bash with the project's `.venv`; Linux/macOS equivalents
are noted where they differ.

---

## 1. Environment

| Item | Verified value |
|---|---|
| OS | Windows 11, CPU training (no GPU used) |
| Python | 3.14.3 (`.venv`) |
| TensorFlow / Keras | 2.22.0 / 3.16.0 |
| scikit-learn | 1.9.1 |
| pandas / NumPy | 3.1.2 / 2.5.5 |
| imbalanced-learn | 0.14.2 |
| Seed | 42 (`config.yaml → project.seed`) |

Versions are recorded automatically in `results/experiment_manifest.json` by
`scripts/generate_docs.py`, so this table can be re-checked after any upgrade.

---

## 2. Setup

```bash
py -3 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m ipykernel install --user --name smartfactory-ai --display-name "Smart Factory AI"
```

`requirements.txt` declares lower bounds only (`tensorflow>=2.16`, etc.). For a
byte-identical environment, pin the versions in §1.

---

## 3. Data acquisition

- **ANN**: automatic. `src/data/load_ann_data.py` downloads the UCI archive and
  extracts `data/raw/ai4i2020.csv` on first use.
  Force refresh:
  `.venv/Scripts/python.exe -c "from src.data.load_ann_data import download_dataset; download_dataset(force=True)"`
- **RNN**: generated, not downloaded.
  `.venv/Scripts/python.exe -c "from src.data.temperature import generate_and_save; generate_and_save()"`

No absolute path is hardcoded: every path is derived from
`Path(__file__).resolve().parents[1]` in `src/config.py`, so the repository can
be cloned anywhere. A grep for `C:\`, `/Users/` and `/home/` in `src/`,
`scripts/`, `tests/` and the documentation returns nothing.

---

## 4. Execution order

```bash
.venv/Scripts/python.exe scripts/run_ann_pipeline.py    # Phase 1 + Phase 2
.venv/Scripts/python.exe scripts/run_rnn_pipeline.py    # models, windows, common targets
.venv/Scripts/python.exe scripts/generate_docs.py       # tables + manifest from artifacts
.venv/Scripts/python.exe -m pytest tests -q             # 80 tests
.venv/Scripts/python.exe scripts/verify_artifacts.py    # reload + re-derive
```

Notebooks (optional, after the pipelines):

```bash
.venv/Scripts/python.exe scripts/build_notebooks.py
.venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.kernel_name=smartfactory-ai notebooks/*.ipynb
```

`build_notebooks.py` rewrites the `.ipynb` sources, so the execution step is
required afterwards to restore outputs. Editing a notebook by hand and then
rebuilding it will discard the edit — change `build_notebooks.py` instead.

---

## 5. What was actually executed (2026-12-07)

| Step | Command | Outcome |
|---|---|---|
| ANN pipeline | `scripts/run_ann_pipeline.py` | exit 0 — 3 imbalance runs + 9 development runs + Phase 2; log in `results/logs/ann_pipeline_corrected.log` |
| RNN pipeline | `scripts/run_rnn_pipeline.py` | exit 0 — comparison + 6 window runs + 6 common-target runs; log in `results/logs/rnn_pipeline_corrected.log` |
| Documentation | `scripts/generate_docs.py` | tables and manifest written from artifacts |
| Tests | `pytest tests -q` | **80 passed**, 0 failed, 0 skipped → `results/TEST_RESULTS.txt` |
| Artifacts | `scripts/verify_artifacts.py` | **ALL ARTIFACTS VERIFIED**, exit 0, max deviation 7.5e-09 → `results/ARTIFACT_VERIFICATION.txt` |
| Notebooks | `nbconvert --execute` on all six | exit 0, 0 error outputs, figures embedded → `results/logs/notebooks_execution.log` |

---

## 6. What was **not** tested

Stated plainly, because a reproducibility claim is only worth what was actually
run:

- **No clean virtual environment was created during this finalisation.** The
  existing `.venv` (Python 3.14.3) was reused; the dependencies were installed
  earlier from `requirements.txt` (`results/logs/pip_install.log`). Fresh-machine
  installation is therefore *documented but not re-verified* here.
- **No full re-execution of both pipelines was performed in this finalisation
  pass.** The persisted artifacts were verified by reloading every model and
  recomputing its metrics (`verify_artifacts.py`), which checks the artifacts
  against the recorded numbers, not the training code from scratch. The
  pipelines themselves were executed end-to-end earlier and their exit-0 logs
  are kept.
- **No cross-platform test.** Only Windows was exercised.
- **No multi-seed run.** Determinism within seed 42 is verified; variance across
  seeds is not measured (see limitations).

---

## 7. Determinism notes

Seeds are set in `src/config.py::set_global_seeds` before every model build
(`random`, `numpy`, `tf.keras.utils.set_random_seed`, plus
`enable_op_determinism`). Consequences:

- Re-running a configuration reproduces its metrics exactly.
- The ANN threshold (0.33) and every reported metric were stable across
  repeated selected-model retrainings during the audit.
- **Training time is wall-clock** and varies with machine load (the same
  deterministic run took 16.7 s, 20.97 s and 70.03 s on a contended machine).
  It is reported as an environment measurement, and the documentation generates
  it from the artifact rather than copying it by hand.

---

## 8. Verifying a clone

The cheapest end-to-end check that a clone is healthy:

```bash
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe scripts/verify_artifacts.py
```

The first checks data shape, preprocessing isolation, model behaviour, selection
policy, threshold policy, common-target alignment and document/artifact
consistency. The second reloads every persisted model and recomputes its
metrics from the persisted data. Both must exit 0.

# Historical RNN window results (pre-correction)

These files are **archived, not current**. They contain the prescribed
window-size experiment exactly as it was produced before the audit: windows
built independently inside each split, so window sizes 6 / 48 / 144 were scored
on 894 / 852 / 756 different test targets.

They were kept so that the earlier numbers remain traceable. The prescribed
experiment is still executed and is still authoritative for the assignment; it
now also records the number of test targets per configuration and an explicit
normalised-MAE label, and an **additional** common-target analysis was added.

| File | Content |
|---|---|
| `window_experiments_independent_test_targets.csv` | the old window table |
| `window_experiments_independent_test_targets.json` | the old window metadata |

Current files:

* `results/rnn/window_experiments.csv` — prescribed experiment (with target counts)
* `results/rnn/common_target_window_experiments.csv` — identical test targets

"""End-to-end RNN pipeline (Part 2).

Usage
-----
    python scripts/run_rnn_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CFG, DIRS, SEED, ensure_dirs, save_json, set_global_seeds  # noqa: E402
from src.data.temperature import generate_and_save, generate_series  # noqa: E402
from src.evaluation.plots import plot_first_days  # noqa: E402
from src.preprocessing.rnn_preprocessing import (  # noqa: E402
    build_rnn_data,
    chronological_split,
    describe_windowing,
    naive_forecast_mae,
)
from src.rnn.experiments import (  # noqa: E402
    run_common_target_window_experiments,
    run_model_comparison,
    run_window_experiments,
)


def main() -> None:
    ensure_dirs()
    set_global_seeds(SEED)

    print("[1/6] Generating the professor's temperature series ...")
    frame = generate_and_save()
    serie = generate_series()
    print(f"      N = {len(serie)}, first values = {serie[:3].round(4)}")
    save_json(
        {
            "formula": (
                "22 + 6.0*sin(2*pi*t/144) + 1.5*sin(2*pi*t/(144*7)) "
                "+ N(0, 0.6)"
            ),
            "seed": int(CFG["rnn"]["seed"]),
            "n_samples": int(CFG["rnn"]["n_samples"]),
            "sampling_minutes": int(CFG["rnn"]["sampling_minutes"]),
            "components": {
                "base_temperature": CFG["rnn"]["base_temp"],
                "daily_amplitude": CFG["rnn"]["daily_amplitude"],
                "daily_period": CFG["rnn"]["daily_period"],
                "weekly_amplitude": CFG["rnn"]["weekly_amplitude"],
                "weekly_period": CFG["rnn"]["daily_period"] * CFG["rnn"]["weekly_period_days"],
                "noise_std": CFG["rnn"]["noise_std"],
            },
            "statistics": {
                "min": float(serie.min()),
                "max": float(serie.max()),
                "mean": float(serie.mean()),
                "std": float(serie.std()),
            },
            "saved_csv": str(frame.shape),
        },
        DIRS["results_rnn"] / "dataset_generation.json",
    )
    plot_first_days(serie)

    print("[2/6] Chronological 70/15/15 split with training-only normalisation ...")
    train_s, val_s, test_s = chronological_split(serie)
    print(f"      train={len(train_s)} val={len(val_s)} test={len(test_s)}")
    data = build_rnn_data(serie, int(CFG["rnn"]["default_window"]))
    save_json(describe_windowing(data), DIRS["results_rnn"] / "windowing_metadata.json")
    mae_naive = naive_forecast_mae(data.X_test, data.y_test)
    print(f"      naive test MAE = {mae_naive:.4f} (normalised, std units)")

    print("[3/6] Training MLP, SimpleRNN and LSTM (15 epochs, batch 64) ...")
    comparison = run_model_comparison(data, seed=SEED)
    print(comparison[["model", "parameters", "test_mae"]].to_string(index=False))

    print("[4/6] Window-size experiments (prescribed): 6 / 48 / 144, independent "
          "windows inside each split ...")
    windows = run_window_experiments(serie, seed=SEED)
    print(windows.to_string(index=False))

    print("[5/6] Additional fairness analysis: identical test targets for all "
          "window sizes ...")
    common = run_common_target_window_experiments(serie, seed=SEED)
    print(common.to_string(index=False))

    print("[6/6] RNN pipeline complete. Artifacts under models/rnn and results/rnn.")


if __name__ == "__main__":
    main()

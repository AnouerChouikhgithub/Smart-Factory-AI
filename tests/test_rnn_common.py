"""RNN tests for the additional common-target fairness analysis."""
from __future__ import annotations

import numpy as np
import pytest

from src.config import CFG, DIRS, load_json
from src.preprocessing.rnn_preprocessing import (
    build_common_target_data,
    build_rnn_data,
    chronological_split,
    common_target_indices,
    fit_normalization,
    test_split_bounds as chrono_test_bounds,
)


def test_common_target_start_keeps_every_window_inside_test(serie):
    windows = [6, 48, 144]
    start, end = common_target_indices(serie, windows)
    test_start, n = chrono_test_bounds(serie)
    assert end == n
    assert start == test_start + max(windows)
    assert start - min(windows) >= test_start
    for window in windows:
        assert start - window >= test_start


def test_common_target_count_is_window_independent(serie):
    windows = [6, 48, 144]
    start, end = common_target_indices(serie, windows)
    counts = {
        window: len(build_common_target_data(serie, window, start).y_test)
        for window in windows
    }
    assert set(counts.values()) == {end - start}


def test_common_targets_are_identical_timestamps(serie):
    """The same target timestamps, in the same order, for every window size."""
    windows = [6, 48, 144]
    start, _end = common_target_indices(serie, windows)
    datas = {w: build_common_target_data(serie, w, start) for w in windows}
    reference = datas[144].y_test
    for window in (6, 48):
        assert np.allclose(datas[window].y_test, reference, atol=1e-6)

    # And those targets are exactly the normalised tail of the series.
    norm = datas[48].normalization
    expected = norm.transform(serie[start:])
    assert np.allclose(reference, expected, atol=1e-5)


def test_common_target_window_uses_only_past_observations(serie):
    windows = [6, 48, 144]
    start, _end = common_target_indices(serie, windows)
    norm = fit_normalization(chronological_split(serie)[0])
    z = norm.transform(serie)
    for window in windows:
        data = build_common_target_data(serie, window, start)
        for offset in (0, 1, len(data.X_test) - 1):
            target = start + offset
            assert np.allclose(
                data.X_test[offset, :, 0], z[target - window : target], atol=1e-5
            )
            assert np.isclose(data.y_test[offset], z[target], atol=1e-5)


def test_common_target_does_not_change_train_or_validation(serie):
    windows = [6, 48, 144]
    start, _end = common_target_indices(serie, windows)
    for window in windows:
        plain = build_rnn_data(serie, window=window)
        common = build_common_target_data(serie, window, start)
        assert np.array_equal(plain.X_train, common.X_train)
        assert np.array_equal(plain.y_train, common.y_train)
        assert np.array_equal(plain.X_val, common.X_val)
        assert np.array_equal(plain.y_val, common.y_val)
        assert plain.normalization.mean == common.normalization.mean
        assert plain.normalization.std == common.normalization.std


def test_common_target_preserves_chronology(serie):
    windows = [6, 48, 144]
    start, _end = common_target_indices(serie, windows)
    test_start, _n = chrono_test_bounds(serie)
    for window in windows:
        data = build_common_target_data(serie, window, start)
        first_input_index = start - window
        assert first_input_index >= test_start
        # The two splits must remain contiguous and unshuffled.
        assert np.array_equal(data.raw_train, serie[: len(data.raw_train)])
        assert np.array_equal(data.raw_val, serie[len(data.raw_train) : test_start])


def test_inverse_normalisation_returns_celsius(serie):
    train, _val, _test = chronological_split(serie)
    norm = fit_normalization(train)
    z = norm.transform(serie[:50])
    recovered = norm.inverse(z)
    assert np.allclose(recovered, serie[:50], atol=1e-9)
    # A normalised MAE is converted to Celsius by multiplying by sigma.
    normalised_mae = 0.12
    errors_normalised = np.full(20, normalised_mae)
    errors_celsius = norm.inverse(errors_normalised) - norm.inverse(np.zeros(20))
    assert float(np.mean(np.abs(errors_celsius))) == pytest.approx(
        normalised_mae * norm.std
    )
    assert norm.std == pytest.approx(float(np.std(train)))


@pytest.mark.skipif(
    not (DIRS["results_rnn"] / "common_target_window_experiments.csv").exists(),
    reason="common-target results not produced yet",
)
def test_common_target_results_share_the_same_sample_count():
    import pandas as pd

    table = pd.read_csv(DIRS["results_rnn"] / "common_target_window_experiments.csv")
    assert set(table["window"]) == {6, 48, 144}
    assert table["n_test_samples"].nunique() == 1
    assert table["target_index_start"].nunique() == 1
    assert table["target_index_end"].nunique() == 1
    meta = load_json(DIRS["results_rnn"] / "common_target_window_experiments.json")
    assert meta["n_samples_per_experiment"] == int(table["n_test_samples"].iloc[0])
    assert meta["metric_scale"].startswith("normalized")


@pytest.mark.skipif(
    not (DIRS["results_rnn"] / "window_experiments.csv").exists(),
    reason="window experiments not produced yet",
)
def test_prescribed_and_common_target_analyses_are_distinct():
    import pandas as pd

    prescribed = pd.read_csv(DIRS["results_rnn"] / "window_experiments.csv")
    common = pd.read_csv(DIRS["results_rnn"] / "common_target_window_experiments.csv")
    # The prescribed experiment still evaluates a different number of targets
    # per window size (900 - window); the fairness analysis does not.
    counts = prescribed.loc[prescribed["model"] == "MLP"].set_index("window")["n_test_samples"]
    assert counts[6] != counts[144]
    assert common["n_test_samples"].nunique() == 1
    # Both report the metric scale explicitly.
    assert set(prescribed["mae_scale"].str.startswith("normalized")) == {True}
    assert set(common["mae_scale"].str.startswith("normalized")) == {True}
    assert float(CFG["rnn"]["default_window"]) == 48

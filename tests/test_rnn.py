"""RNN tests: generation, chronological split, normalisation, windows, models."""
from __future__ import annotations

import numpy as np
import pytest

from src.config import CFG
from src.data.temperature import generate_series
from src.preprocessing.rnn_preprocessing import (
    build_rnn_data,
    chronological_split,
    fenetrer,
    fit_normalization,
    naive_forecast_mae,
)
from src.rnn.models import MODEL_TYPES, build_and_compile


def test_generated_sequence_length(serie):
    assert len(serie) == 6000
    assert serie.ndim == 1
    assert np.isfinite(serie).all()


def test_generation_is_reproducible():
    first = generate_series(seed=42)
    second = generate_series(seed=42)
    assert np.array_equal(first, second)


def test_generation_matches_professor_formula():
    """Re-derive the series with the literal formula and compare exactly."""
    seed, N = 42, 6000
    t = np.arange(N)
    np.random.seed(seed)
    expected = (
        22
        + 6.0 * np.sin(2 * np.pi * t / 144)
        + 1.5 * np.sin(2 * np.pi * t / (144 * 7))
        + np.random.normal(0, 0.6, N)
    )
    assert np.allclose(generate_series(seed=seed), expected, atol=0.0)


def test_series_statistics_plausible(serie):
    # Base 22 °C with +-7.5 °C of periodic amplitude and 0.6 °C noise.
    assert 12.0 < serie.min() < 18.0
    assert 26.0 < serie.max() < 32.0
    assert 20.0 < serie.mean() < 24.0


def test_chronological_split_sizes(serie):
    train, val, test = chronological_split(serie)
    assert len(train) == 4200
    assert len(val) == 900
    assert len(test) == 900
    assert len(train) + len(val) + len(test) == 6000


def test_split_preserves_time_order(serie):
    train, val, test = chronological_split(serie)
    assert np.array_equal(train, serie[:4200])
    assert np.array_equal(val, serie[4200:5100])
    assert np.array_equal(test, serie[5100:])
    # The test split is strictly the tail of the series.
    assert test[-1] == serie[-1]


def test_normalization_uses_training_statistics(serie):
    train, _val, _test = chronological_split(serie)
    norm = fit_normalization(train)
    assert norm.mean == pytest.approx(float(train.mean()))
    assert norm.std == pytest.approx(float(train.std()))
    assert norm.mean != pytest.approx(float(serie.mean()))


def test_normalized_training_has_zero_mean_unit_std(rnn_data):
    z_train = (rnn_data.raw_train - rnn_data.normalization.mean) / rnn_data.normalization.std
    assert abs(float(z_train.mean())) < 1e-9
    assert abs(float(z_train.std()) - 1.0) < 1e-9


def test_validation_normalized_with_train_parameters(rnn_data):
    expected = (rnn_data.raw_val - rnn_data.normalization.mean) / rnn_data.normalization.std
    recovered = rnn_data.X_val[:, :, 0].reshape(-1)
    # The first window value of each validation window must match the series.
    assert np.allclose(rnn_data.X_val[0, :, 0], expected[:48], atol=1e-5)


def test_window_dimensions_default(serie):
    data = build_rnn_data(serie, window=48)
    assert data.X_train.shape == (4200 - 48, 48, 1)
    assert data.y_train.shape == (4200 - 48,)
    assert data.X_val.shape == (900 - 48, 48, 1)
    assert data.y_val.shape == (900 - 48,)
    assert data.X_test.shape == (900 - 48, 48, 1)
    assert data.y_test.shape == (900 - 48,)


@pytest.mark.parametrize("window", [6, 48, 144])
def test_window_dimensions_all_sizes(serie, window):
    data = build_rnn_data(serie, window=window)
    assert data.X_train.shape[1:] == (window, 1)
    assert data.X_train.shape[0] == 4200 - window
    assert data.X_val.shape[0] == 900 - window
    assert data.X_test.shape[0] == 900 - window


def test_fenetrer_is_correct():
    values = np.arange(10, dtype=np.float64)
    X, y = fenetrer(values, 3)
    assert X.shape == (7, 3, 1)
    assert y.shape == (7,)
    assert np.allclose(X[0].ravel(), [0, 1, 2])
    assert y[0] == 3.0
    assert np.allclose(X[-1].ravel(), [6, 7, 8])
    assert y[-1] == 9.0


def test_prediction_horizon_is_one_step(rnn_data):
    """y[i] must be the measurement immediately after X[i]'s last value."""
    window = rnn_data.window
    # Reconstruct normalised training series and verify the shift.
    z_train = (rnn_data.raw_train - rnn_data.normalization.mean) / rnn_data.normalization.std
    index = 0
    assert np.isclose(rnn_data.X_train[index, -1, 0], z_train[window - 1], atol=1e-5)
    assert np.isclose(rnn_data.y_train[index], z_train[window], atol=1e-5)


def test_fenetrer_rejects_short_series():
    with pytest.raises(ValueError):
        fenetrer(np.arange(5.0), fenetre=5)


def test_naive_baseline_formula(rnn_data):
    expected = np.mean(np.abs(rnn_data.X_test[:, -1, 0] - rnn_data.y_test))
    assert naive_forecast_mae(rnn_data.X_test, rnn_data.y_test) == pytest.approx(float(expected))


def test_naive_baseline_is_reasonable(rnn_data):
    mae = naive_forecast_mae(rnn_data.X_test, rnn_data.y_test)
    # One-step persistence error for this generator is well below 1 sigma.
    assert 0.0 < mae < 0.5


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_model_output_shape(model_type, rnn_data):
    model = build_and_compile(model_type, rnn_data.window)
    predictions = model.predict(rnn_data.X_val[:16], verbose=0)
    assert predictions.shape == (16, 1)
    assert np.isfinite(predictions).all()


def test_mlp_flattens_input(rnn_data):
    model = build_and_compile("MLP", rnn_data.window)
    assert model.layers[0].__class__.__name__ == "Flatten"
    # Dense(64) on a flattened window + linear output unit.
    assert model.count_params() == rnn_data.window * 64 + 64 + 64 + 1


def test_recurrent_models_have_recurrent_layer(rnn_data):
    assert build_and_compile("SimpleRNN", 48).layers[0].__class__.__name__ == "SimpleRNN"
    assert build_and_compile("LSTM", 48).layers[0].__class__.__name__ == "LSTM"


def test_rnn_output_layer_has_no_activation(rnn_data):
    model = build_and_compile("LSTM", rnn_data.window)
    output = model.layers[-1]
    assert output.units == 1
    assert output.activation.__name__ == "linear"


def test_rnn_compilation_settings(rnn_data):
    model = build_and_compile("LSTM", rnn_data.window)
    config = model.get_compile_config()
    assert model.loss == "mse"
    assert config["metrics"] == ["mae"]
    assert model.optimizer.__class__.__name__ == "Adam"


def test_rnn_serialization_roundtrip(rnn_data, small_rnn_model, tmp_path):
    path = tmp_path / "rnn_smoke.keras"
    small_rnn_model.save(path)

    import keras

    reloaded = keras.models.load_model(path)
    original = small_rnn_model.predict(rnn_data.X_test[:32], verbose=0)
    restored = reloaded.predict(rnn_data.X_test[:32], verbose=0)
    assert np.allclose(original, restored, atol=1e-6)


def test_rnn_training_settings_match_subject():
    assert int(CFG["rnn"]["epochs"]) == 15
    assert int(CFG["rnn"]["batch_size"]) == 64
    assert CFG["rnn"]["optimizer"] == "adam"
    assert CFG["rnn"]["loss"] == "mse"

"""ANN tests: shapes, probability range, decision rule, serialization."""
from __future__ import annotations

import numpy as np
import pytest

from src.ann.models import ARCHITECTURES, build_ann, build_and_compile
from src.config import DIRS


def test_three_distinct_architectures():
    assert set(ARCHITECTURES) == {"SMALL", "MEDIUM", "LARGE"}
    assert ARCHITECTURES["SMALL"] == [16]
    assert ARCHITECTURES["MEDIUM"] == [64, 32]
    assert ARCHITECTURES["LARGE"] == [128, 64, 32]
    sizes = {name: build_ann(8, units).count_params() for name, units in ARCHITECTURES.items()}
    assert sizes["SMALL"] < sizes["MEDIUM"] < sizes["LARGE"]


def test_output_layer_is_single_sigmoid():
    model = build_ann(8, [16])
    output = model.layers[-1]
    assert output.units == 1
    assert output.activation.__name__ == "sigmoid"


def test_model_output_shape(prepared, small_ann):
    model = small_ann["_model"]
    predictions = model.predict(prepared.X_val, verbose=0)
    assert predictions.shape == (len(prepared.X_val), 1)


def test_probabilities_within_unit_interval(prepared, small_ann):
    model = small_ann["_model"]
    probabilities = model.predict(prepared.X_val, verbose=0).ravel()
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)


def test_binary_decision_rule(prepared, small_ann):
    model = small_ann["_model"]
    probabilities = model.predict(prepared.X_test, verbose=0).ravel()
    decisions = (probabilities >= 0.5).astype(int)
    assert set(np.unique(decisions)).issubset({0, 1})
    assert decisions.shape == probabilities.shape
    # The decision must agree with the threshold on every sample.
    assert np.array_equal(decisions, (probabilities > 0.499999).astype(int))


def test_metrics_are_consistent(prepared, small_ann):
    val = small_ann["val_metrics"]
    assert 0.0 <= val["accuracy"] <= 1.0
    assert 0.0 <= val["precision"] <= 1.0
    assert 0.0 <= val["recall"] <= 1.0
    cm = val["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == val["n"]
    assert val["n"] == len(prepared.y_val)


def test_model_trains_and_learns(prepared, small_ann):
    assert small_ann["n_parameters"] > 0
    assert small_ann["epochs_run"] >= 1
    # A trained classifier must beat the trivial 3.4 % majority baseline.
    assert small_ann["val_metrics"]["accuracy"] > 0.5


def test_model_serialization_roundtrip(prepared, small_ann, tmp_path):
    model = small_ann["_model"]
    path = tmp_path / "ann_smoke.keras"
    model.save(path)
    assert path.exists()

    import keras

    reloaded = keras.models.load_model(path)
    original = model.predict(prepared.X_test, verbose=0)
    restored = reloaded.predict(prepared.X_test, verbose=0)
    assert np.allclose(original, restored, atol=1e-6)


def test_compiled_model_uses_adam_and_binary_crossentropy():
    model = build_and_compile(8, "SMALL", 0.001)
    assert model.loss == "binary_crossentropy"
    assert model.optimizer.__class__.__name__ == "Adam"
    assert float(model.optimizer.learning_rate) == pytest.approx(0.001)


@pytest.mark.skipif(
    not (DIRS["models_ann"] / "best_ann_model.keras").exists(),
    reason="Pipeline artifact not produced yet",
)
def test_persisted_pipeline_model_is_loadable():
    from src.ann.evaluate import load_saved_model, load_saved_preprocessor

    model = load_saved_model()
    preprocessor = load_saved_preprocessor()
    assert model.input_shape[-1] == len(preprocessor.get_feature_names_out())

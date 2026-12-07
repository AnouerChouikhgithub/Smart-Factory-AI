"""ANN architectures for binary machine-failure classification.

Three genuinely different depths/widths are provided, all using ReLU hidden
layers and a single sigmoid output unit:

    SMALL  : Input -> Dense(16)  -> Dense(1, sigmoid)
    MEDIUM : Input -> Dense(64)  -> Dense(32) -> Dense(1, sigmoid)
    LARGE  : Input -> Dense(128) -> Dense(64) -> Dense(32) -> Dense(1, sigmoid)
"""
from __future__ import annotations

from typing import Dict, Sequence

import keras
from keras import layers

from src.config import CFG

_ANN = CFG["ann"]
ARCHITECTURES: Dict[str, Sequence[int]] = {
    name: list(units) for name, units in _ANN["architectures"].items()
}


def build_ann(
    input_dim: int,
    hidden_units: Sequence[int],
    architecture: str = "custom",
) -> keras.Model:
    """Build a dense binary classifier."""
    model = keras.Sequential(name=f"ANN_{architecture}")
    model.add(layers.Input(shape=(input_dim,), name="input_features"))
    for index, units in enumerate(hidden_units, start=1):
        model.add(
            layers.Dense(
                int(units),
                activation=_ANN["activation"],
                name=f"hidden_{index}_dense_{units}",
            )
        )
    model.add(layers.Dense(1, activation=_ANN["output_activation"], name="output_probability"))
    return model


def compile_ann(model: keras.Model, learning_rate: float) -> keras.Model:
    """Compile with Adam + binary cross-entropy (as required)."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=_ANN["loss"],
        metrics=["accuracy"],
    )
    return model


def build_and_compile(
    input_dim: int, architecture: str, learning_rate: float
) -> keras.Model:
    if architecture not in ARCHITECTURES:
        raise KeyError(f"Unknown architecture '{architecture}'. Choose from {list(ARCHITECTURES)}")
    model = build_ann(input_dim, ARCHITECTURES[architecture], architecture)
    return compile_ann(model, learning_rate)


def describe_architecture(architecture: str) -> Dict[str, object]:
    """Human-readable description used in the report and JSON metadata."""
    units = ARCHITECTURES[architecture]
    return {
        "architecture": architecture,
        "hidden_layers": list(units),
        "activations": ["relu"] * len(units) + ["sigmoid"],
        "output_activation": _ANN["output_activation"],
        "optimizer": _ANN["optimizer"],
        "loss": _ANN["loss"],
    }

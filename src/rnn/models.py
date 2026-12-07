"""MLP / SimpleRNN / LSTM regressors exactly as specified in the subject.

    MLP       : Input(48,1) -> Flatten -> Dense(64, relu) -> Dense(1)
    SimpleRNN : Input(48,1) -> SimpleRNN(32)               -> Dense(1)
    LSTM      : Input(48,1) -> LSTM(32)                    -> Dense(1)

The output Dense layer has NO activation: this is a regression problem.
"""
from __future__ import annotations

from typing import Dict

import keras
from keras import layers

from src.config import CFG

_RNN = CFG["rnn"]
MODEL_TYPES = ("MLP", "SimpleRNN", "LSTM")


def build_series_model(model_type: str, window: int) -> keras.Model:
    """Build one of the three prescribed architectures."""
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type must be one of {MODEL_TYPES}, got '{model_type}'")

    model = keras.Sequential(name=f"{model_type}_w{window}")
    model.add(layers.Input(shape=(int(window), 1), name="history_window"))

    if model_type == "MLP":
        model.add(layers.Flatten(name="flatten"))
        model.add(layers.Dense(int(_RNN["architectures"]["MLP"]["hidden_units"]),
                               activation="relu", name="dense_64"))
    elif model_type == "SimpleRNN":
        model.add(layers.SimpleRNN(int(_RNN["architectures"]["SimpleRNN"]["units"]),
                                   name="simple_rnn_32"))
    else:
        model.add(layers.LSTM(int(_RNN["architectures"]["LSTM"]["units"]), name="lstm_32"))

    model.add(layers.Dense(1, name="regression_output"))  # linear by design
    return model


def compile_series_model(model: keras.Model) -> keras.Model:
    """Compile with the professor's settings: adam, mse, mae."""
    model.compile(
        optimizer=_RNN["optimizer"],
        loss=_RNN["loss"],
        metrics=list(_RNN["metrics"]),
    )
    return model


def build_and_compile(model_type: str, window: int) -> keras.Model:
    return compile_series_model(build_series_model(model_type, window))


def describe(model_type: str, window: int) -> Dict[str, object]:
    return {
        "model": model_type,
        "window": int(window),
        "input_shape": [int(window), 1],
        "output_activation": None,
        "optimizer": _RNN["optimizer"],
        "loss": _RNN["loss"],
        "metrics": list(_RNN["metrics"]),
        "epochs": int(_RNN["epochs"]),
        "batch_size": int(_RNN["batch_size"]),
    }

"""Shared fixtures for the test-suite.

Fixtures are session-scoped so the data pipeline is built once per run.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SEED, ensure_dirs, set_global_seeds  # noqa: E402

ensure_dirs()
set_global_seeds(SEED)


@pytest.fixture(scope="session")
def raw_frame():
    from src.data.load_ann_data import download_dataset

    return download_dataset()


@pytest.fixture(scope="session")
def cleaned_frame(raw_frame):
    from src.preprocessing.ann_preprocessing import clean_dataset

    frame, _report = clean_dataset(raw_frame)
    return frame


@pytest.fixture(scope="session")
def splits(cleaned_frame):
    from src.preprocessing.ann_preprocessing import split_dataset

    return split_dataset(cleaned_frame, seed=SEED)


@pytest.fixture(scope="session")
def prepared(splits):
    from src.preprocessing.ann_preprocessing import prepare

    return prepare(splits)


@pytest.fixture(scope="session")
def small_ann(prepared):
    """A tiny, quickly trained ANN shared by several assertions."""
    from src.ann.train import run_experiment

    return run_experiment(
        prepared,
        architecture="SMALL",
        learning_rate=0.001,
        strategy="class_weight",
        max_epochs=3,
        calculate_test=False,
    )


@pytest.fixture(scope="session")
def serie():
    from src.data.temperature import generate_series

    return generate_series()


@pytest.fixture(scope="session")
def rnn_data(serie):
    from src.preprocessing.rnn_preprocessing import build_rnn_data

    return build_rnn_data(serie, window=48)


@pytest.fixture(scope="session")
def small_rnn_model(rnn_data):
    """A one-epoch SimpleRNN used for output-shape and reload checks."""
    from src.config import set_global_seeds

    set_global_seeds(SEED)
    from src.rnn.models import build_and_compile

    model = build_and_compile("SimpleRNN", rnn_data.window)
    model.fit(
        rnn_data.X_train,
        rnn_data.y_train,
        epochs=1,
        batch_size=512,
        validation_data=(rnn_data.X_val, rnn_data.y_val),
        verbose=0,
    )
    return model

"""IoT temperature series generator (professor-provided formula, verbatim).

The series models a temperature sensor reporting one measurement every 10
minutes (144 measurements per day) with a daily cycle, a weekly cycle and
Gaussian noise.

    N = 6000
    t = np.arange(N)
    serie = (22
             + 6.0 * sin(2*pi*t / 144)
             + 1.5 * sin(2*pi*t / (144*7))
             + N(0, 0.6))

The formula is reproduced exactly; ``np.random.seed(SEED)`` is applied
immediately before the noise draw so the sequence is bit-reproducible.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import CFG

_RNN = CFG["rnn"]


def generate_series(seed: Optional[int] = None, n_samples: Optional[int] = None) -> np.ndarray:
    """Generate the temperature series exactly as prescribed in the subject.

    Parameters
    ----------
    seed
        Overrides ``rnn.seed`` from ``config.yaml``.
    n_samples
        Overrides ``rnn.n_samples`` (default 6000).

    Returns
    -------
    numpy.ndarray
        The raw (un-normalised) series of length ``n_samples``.
    """
    seed = int(_RNN["seed"] if seed is None else seed)
    N = int(_RNN["n_samples"] if n_samples is None else n_samples)
    t = np.arange(N)

    np.random.seed(seed)  # exactly as the subject prescribes
    serie = (
        _RNN["base_temp"]
        + _RNN["daily_amplitude"] * np.sin(2 * np.pi * t / _RNN["daily_period"])
        + _RNN["weekly_amplitude"]
        * np.sin(2 * np.pi * t / (_RNN["daily_period"] * _RNN["weekly_period_days"]))
        + np.random.normal(0, _RNN["noise_std"], N)
    )
    return serie


def generate_and_save(destination: Optional[Path] = None) -> pd.DataFrame:
    """Generate the series and persist it (raw values) as CSV."""
    from src.config import DIRS, resolve

    serie = generate_series()
    frame = pd.DataFrame(
        {
            "index": np.arange(len(serie)),
            "timestamp_minutes": np.arange(len(serie)) * _RNN["sampling_minutes"],
            "temperature": serie,
        }
    )
    target = Path(destination) if destination else resolve(CFG["data"]["rnn_generated"])
    DIRS["data_generated"].mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return frame

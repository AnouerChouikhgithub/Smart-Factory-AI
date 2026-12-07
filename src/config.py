"""Central configuration, path resolution and reproducibility helpers.

Every module imports configuration from here so that a single ``config.yaml``
drives all experiments.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

DIRS = {
    "data_raw": PROJECT_ROOT / "data" / "raw",
    "data_processed": PROJECT_ROOT / "data" / "processed",
    "data_generated": PROJECT_ROOT / "data" / "generated",
    "figures_ann": PROJECT_ROOT / "results" / "ann" / "figures",
    "figures_rnn": PROJECT_ROOT / "results" / "rnn" / "figures",
    "figures_global": PROJECT_ROOT / "results" / "figures",
    "results_ann": PROJECT_ROOT / "results" / "ann",
    "results_rnn": PROJECT_ROOT / "results" / "rnn",
    "models_ann": PROJECT_ROOT / "models" / "ann",
    "models_rnn": PROJECT_ROOT / "models" / "rnn",
    "notebooks": PROJECT_ROOT / "notebooks",
    "docs": PROJECT_ROOT / "docs",
}


def ensure_dirs() -> None:
    """Create every directory the project writes to."""
    for path in DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def path(key: str) -> Path:
    """Return a registered project path."""
    return DIRS[key]


def load_config() -> Dict[str, Any]:
    """Read and return ``config.yaml`` as a dictionary."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


CFG: Dict[str, Any] = load_config()
SEED: int = int(CFG["project"]["seed"])


def resolve(relative: str) -> Path:
    """Resolve a project-relative path from the config file."""
    return PROJECT_ROOT / relative


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_global_seeds(seed: int = SEED) -> None:
    """Seed Python, NumPy and (when available) TensorFlow/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    random.seed(seed)
    np.random.seed(seed)
    try:  # TensorFlow is imported lazily so pure-data scripts stay fast.
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        tf.config.experimental.enable_op_determinism()
    except Exception:  # pragma: no cover - TF optional for data-only scripts
        pass


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------
def save_json(payload: Dict[str, Any], destination: Path) -> Path:
    """Write a dictionary as indented JSON (UTF-8)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    return destination


def load_json(source: Path) -> Dict[str, Any]:
    with open(source, "r", encoding="utf-8") as handle:
        return json.load(handle)


def setup_matplotlib() -> None:
    """Use a headless backend and a consistent visual theme."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.autolayout": True,
            "font.size": 10,
        }
    )

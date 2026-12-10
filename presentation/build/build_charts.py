"""Render presentation charts from the verified project artifacts.

Every value plotted here is read from ``results/`` at render time, so the deck
charts cannot drift from the audited numbers. The charts are re-plots in the
presentation's dark theme; the light-theme source figures stay in
``results/{ann,rnn}/figures/``.

Run:  .venv/Scripts/python.exe presentation/build/build_charts.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "presentation" / "assets" / "charts"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#101827"
STEEL = "#17263B"
CYAN = "#00C2D1"
ORANGE = "#FF9F43"
WHITE = "#FFFFFF"
GREY = "#CBD5E1"
DIM = "#7C8DA6"
GRID = "#22314A"

plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "font.size": 12,
        "text.color": GREY,
        "axes.labelcolor": GREY,
        "axes.edgecolor": "#3B4E68",
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "grid.color": GRID,
        "grid.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.labelcolor": GREY,
        "figure.dpi": 220,
    }
)


def load_json(rel: str):
    with open(ROOT / rel, encoding="utf-8") as fh:
        return json.load(fh)


def load_csv(rel: str) -> list[dict]:
    with open(ROOT / rel, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  {name}")


# --------------------------------------------------------------------------- #
# ANN — class distribution
# --------------------------------------------------------------------------- #
def chart_imbalance() -> None:
    dist = load_json("results/ann/dataset_overview.json")["target_distribution"]
    no_fail, fail = int(dist["0"]), int(dist["1"])
    total = no_fail + fail

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bars = ax.barh(["No failure", "Failure"], [no_fail, fail], color=[CYAN, ORANGE], height=0.5, zorder=3)
    ax.set_xlim(0, total * 1.18)
    ax.invert_yaxis()
    ax.grid(False)
    ax.tick_params(axis="y", labelsize=15, length=0)
    ax.set_xticks([])
    for sp in ("bottom", "left"):
        ax.spines[sp].set_visible(False)
    for bar, v in zip(bars, [no_fail, fail]):
        ax.text(v + total * 0.025, bar.get_y() + bar.get_height() / 2,
                f"{v:,}    {v / total * 100:.2f} %", va="center", fontsize=15, color=WHITE, fontweight="bold")
    save(fig, "chart_imbalance.png")


# --------------------------------------------------------------------------- #
# ANN — the nine-run grid: validation accuracy by capacity and learning rate
# --------------------------------------------------------------------------- #
def chart_params_accuracy() -> None:
    """Validation accuracy across the nine runs, one line per learning rate.

    A line chart across capacity keeps every value visible without a truncated
    bar baseline, which would silently exaggerate the differences.
    """
    rows = load_csv("results/ann/ann_experiments.csv")
    archs = ["SMALL", "MEDIUM", "LARGE"]
    lrs = ["0.01", "0.001", "0.0001"]
    color = {"0.01": CYAN, "0.001": "#9FB3C8", "0.0001": "#5B7590"}
    params = {a: int(next(r["n_parameters"] for r in rows if r["architecture"] == a)) for a in archs}
    val = {(r["architecture"], r["learning_rate"]): float(r["val_accuracy"]) for r in rows}

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for lr in lrs:
        ys = [val[(a, lr)] for a in archs]
        ax.plot(range(3), ys, "-o", color=color[lr], lw=2.1, ms=8.5, mec=NAVY, mew=1.3, zorder=3,
                label=f"lr = {lr}")
        ax.text(2.10, ys[-1], f"{ys[-1]:.3f}", color=color[lr], fontsize=9.4, va="center")

    ax.scatter([1], [val[("MEDIUM", "0.01")]], s=300, facecolor="none", edgecolor=ORANGE, linewidth=1.9, zorder=4)
    ax.annotate("selected", xy=(1, val[("MEDIUM", "0.01")]), xytext=(1.0, 0.9816), ha="center", fontsize=10.5,
                color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.0))

    labels = [a + chr(10) + f"{params[a]:,} params" for a in archs]
    ax.set_xticks(range(3), labels)
    ax.set_xlim(-0.35, 2.55)
    ax.set_ylim(0.9685, 0.9828)
    ax.set_yticks([0.970, 0.975, 0.980])
    ax.set_ylabel("Validation accuracy", fontsize=11)
    ax.tick_params(axis="x", labelsize=11, length=0, pad=8)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.0), ncol=3, fontsize=10, handlelength=1.6,
              columnspacing=1.6)
    save(fig, "chart_params_accuracy.png")


# --------------------------------------------------------------------------- #
# ANN — confusion matrix with the missed failures called out
# --------------------------------------------------------------------------- #
def chart_confusion() -> None:
    cm = load_json("results/ann/final_evaluation.json")["test_metrics"]["confusion_matrix"]
    grid = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]

    fig, ax = plt.subplots(figsize=(4.9, 4.3))
    ax.set_axis_off()
    ax.set_xlim(-0.02, 2)
    ax.set_ylim(-0.02, 2)
    ax.add_patch(Rectangle((0, 1), 1, 1, facecolor=CYAN, alpha=0.88))
    ax.add_patch(Rectangle((1, 1), 1, 1, facecolor=STEEL))
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=ORANGE, alpha=0.94))
    ax.add_patch(Rectangle((1, 0), 1, 1, facecolor=CYAN, alpha=0.26))

    ax.text(0.5, 1.52, f"{grid[0][0]:,}", ha="center", va="center", fontsize=33, color=NAVY, fontweight="bold")
    ax.text(0.5, 1.19, "true negatives", ha="center", va="center", fontsize=10, color=NAVY)
    ax.text(1.5, 1.52, f"{grid[0][1]}", ha="center", va="center", fontsize=33, color=WHITE, fontweight="bold")
    ax.text(1.5, 1.19, "false alarms", ha="center", va="center", fontsize=10, color=GREY)
    ax.text(0.5, 0.44, f"{grid[1][0]}", ha="center", va="center", fontsize=33, color=NAVY, fontweight="bold")
    ax.text(0.5, 0.16, "MISSED failures", ha="center", va="center", fontsize=10, color=NAVY, fontweight="bold")
    ax.text(1.5, 0.52, f"{grid[1][1]}", ha="center", va="center", fontsize=33, color=NAVY, fontweight="bold")
    ax.text(1.5, 0.24, "detected", ha="center", va="center", fontsize=10, color=GREY)

    ax.text(0.5, 2.1, "predicted: no failure", ha="center", fontsize=10.5, color=GREY)
    ax.text(1.5, 2.1, "predicted: failure", ha="center", fontsize=10.5, color=GREY)
    ax.text(-0.09, 1.5, "no\nfailure", ha="right", va="center", fontsize=10.5, color=GREY, linespacing=1.4)
    ax.text(-0.09, 0.5, "failure", ha="right", va="center", fontsize=10.5, color=GREY)
    save(fig, "chart_confusion.png")


# --------------------------------------------------------------------------- #
# RNN — temperature series and the chronological split
# --------------------------------------------------------------------------- #
def chart_temperature() -> None:
    d = np.genfromtxt(ROOT / "data" / "generated" / "temperature_series.csv", delimiter=",", names=True)
    t, y = d["index"], d["temperature"]
    n = len(y)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)

    fig, ax = plt.subplots(figsize=(11.6, 2.55))
    ax.plot(t[:n_train], y[:n_train], color=CYAN, lw=0.85, zorder=3)
    ax.plot(t[n_train:n_train + n_val], y[n_train:n_train + n_val], color=ORANGE, lw=0.85, zorder=3)
    ax.plot(t[n_train + n_val:], y[n_train + n_val:], color=WHITE, lw=0.85, zorder=3)
    for x in (n_train, n_train + n_val):
        ax.axvline(x, color="#4C6383", lw=1.0, ls=(0, (3, 3)), zorder=2)

    ax.set_xlim(0, n)
    ax.set_ylim(12.2, 32.4)
    ax.set_ylabel("Temperature (°C)", fontsize=10)
    ax.set_xlabel("measurement index — one point every 10 minutes", fontsize=10.5)
    ax.tick_params(labelsize=10)
    ax.text(n_train / 2, 30.9, "TRAIN · 70 %", color=CYAN, fontsize=11, ha="center", fontweight="bold")
    ax.text(n_train + n_val / 2, 30.9, "VAL", color=ORANGE, fontsize=11, ha="center", fontweight="bold")
    ax.text(n_train + n_val + (n - n_train - n_val) * 0.55, 30.9, "TEST · 15 %", color=WHITE, fontsize=11,
            ha="center", fontweight="bold")
    save(fig, "chart_temperature.png")


# --------------------------------------------------------------------------- #
# RNN — the four forecasters at window 48
# --------------------------------------------------------------------------- #
def chart_model_mae() -> None:
    comp = load_json("results/rnn/model_comparison.json")["comparison"]
    names = [c["model"] for c in comp]
    vals = [c["test_mae_celsius"] for c in comp]
    best = int(np.argmin(vals))
    colors = [DIM, GREY, CYAN, CYAN]
    colors[best] = ORANGE

    fig, ax = plt.subplots(figsize=(6.3, 3.45))
    bars = ax.bar(names, vals, color=colors, width=0.54, zorder=3)
    for i, (bar, v) in enumerate(zip(bars, vals)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.4f}", ha="center", va="bottom",
                fontsize=13, color=WHITE, fontweight="bold" if i == best else "normal", zorder=6)
    ax.set_ylim(0, 0.92)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Test MAE (°C)", fontsize=11.5)
    ax.tick_params(axis="x", labelsize=12.5, length=0, pad=6)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(axis="x", visible=False)
    save(fig, "chart_model_mae.png")


# --------------------------------------------------------------------------- #
# RNN — window-size sensitivity (prescribed evaluation)
# --------------------------------------------------------------------------- #
def chart_windows() -> None:
    data = load_json("results/rnn/window_experiments.json")
    windows = data["windows"]
    mlp = [data["results"][f"MLP_w{w}"]["test_mae_celsius"] for w in windows]
    lstm = [data["results"][f"LSTM_w{w}"]["test_mae_celsius"] for w in windows]

    fig, ax = plt.subplots(figsize=(6.4, 3.45))
    x = np.arange(len(windows))
    w = 0.32
    b1 = ax.bar(x - w / 2, mlp, w, color=GREY, zorder=3, label="MLP")
    b2 = ax.bar(x + w / 2, lstm, w, color=CYAN, zorder=3, label="LSTM")
    best = max(range(len(windows)), key=lambda i: -lstm[i])
    ax.annotate("best", xy=(best + w / 2, lstm[best]), xytext=(0, 26), textcoords="offset points",
                ha="center", fontsize=10, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.0))
    ax.set_xticks(x, [f"{wv}\n({wv // 6} h)" for wv in windows])
    ax.set_ylim(0, 0.84)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Test MAE (°C)", fontsize=11)
    ax.set_xlabel("input window — measurements", fontsize=10.5)
    ax.tick_params(labelsize=10.5, length=0)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, fontsize=10.5, handlelength=1.2)
    save(fig, "chart_windows.png")


def main() -> None:
    print("Rendering presentation charts from project artifacts …")
    for fn in (
        chart_imbalance,
        chart_params_accuracy,
        chart_confusion,
        chart_temperature,
        chart_model_mae,
        chart_windows,
    ):
        fn()
    print("done:", OUT)


if __name__ == "__main__":
    main()

"""Exploration du dataset : effectifs par classe, exemples, longueurs utiles, formes moyennes.

    python -m src.eda --data_dir data/heartbeat --out results/eda
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import plots
from .data import CLASS_NAMES, NUM_CLASSES, class_counts, load_splits
from .metrics import effective_length
from .utils import save_json


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/heartbeat")
    p.add_argument("--out", default="results/eda")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    out = Path(a.out)
    s = load_splits(a.data_dir, 0.1, a.seed)
    counts = {"train": class_counts(s.y_train), "validation": class_counts(s.y_val), "test": class_counts(s.y_test)}
    plots.plot_class_distribution(counts, out / "class_distribution.png")
    rng = np.random.default_rng(0)
    ex = {}
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(s.y_train == c)
        ex[CLASS_NAMES[c]] = s.x_train[rng.choice(idx, min(8, len(idx)), replace=False)]
    plots.plot_beat_grid(ex, out / "examples_per_class.png", 8, title="Exemples réels tirés au hasard (train)",
                         color=plots.REAL_COLOR)
    plots.plot_mean_std({k: s.x_train[s.y_train == i] for i, k in enumerate(CLASS_NAMES)}, None,
                        out / "mean_std_real.png")
    lengths = {CLASS_NAMES[c]: effective_length(s.x_train[s.y_train == c]) for c in range(NUM_CLASSES)}
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.boxplot(list(lengths.values()), tick_labels=list(lengths))
    ax.set_ylabel("longueur utile (échantillons à 125 Hz)")
    ax.set_title("Longueur des battements avant remplissage par des zéros")
    fig.tight_layout(); fig.savefig(out / "lengths.png", dpi=130); plt.close(fig)
    total = sum(counts["train"].values())
    stats = {
        "counts": counts,
        "train_proportions": {c: v / total for c, v in counts["train"].items()},
        "amplitude_range": [float(s.x_train.min()), float(s.x_train.max())],
        "median_length": {c: float(np.median(v)) for c, v in lengths.items()},
        "exact_duplicates_train": int(len(s.x_train) - len(np.unique(s.x_train, axis=0))),
    }
    save_json(stats, out / "eda_stats.json")
    for k, v in counts.items():
        print(k, v)
    print("médiane des longueurs :", stats["median_length"])
    print(f"figures dans {out}")


if __name__ == "__main__":
    main()

"""Figures communes (matplotlib, sans affichage écran)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REAL_COLOR = "#2a6fdb"
SYNTH_COLOR = "#e4572e"
TIME_S = np.arange(187) / 125.0  # 125 Hz


def _save(fig, path):
    if path is None:
        return fig
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return None


def plot_beat_grid(x_by_class: dict[str, np.ndarray], path=None, n_per_class: int = 6, title: str = "",
                   color: str = SYNTH_COLOR):
    """Grille : une ligne par classe, n_per_class battements (pris dans l'ordre, donc non triés par qualité)."""
    classes = list(x_by_class)
    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(2.1 * n_per_class, 1.6 * len(classes)),
                             sharex=True, sharey=True, squeeze=False)
    for r, c in enumerate(classes):
        x = x_by_class[c]
        for k in range(n_per_class):
            ax = axes[r, k]
            if k < len(x):
                ax.plot(TIME_S, x[k], color=color, lw=1)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ax.set_ylabel(c, rotation=0, labelpad=12, fontsize=11, fontweight="bold")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_real_vs_synth(real_by_class, synth_by_class, path=None, n: int = 4):
    classes = list(synth_by_class)
    fig, axes = plt.subplots(len(classes), 2 * n, figsize=(1.8 * 2 * n, 1.5 * len(classes)),
                             sharex=True, sharey=True, squeeze=False)
    for r, c in enumerate(classes):
        for k in range(n):
            for j, (data, col) in enumerate([(real_by_class[c], REAL_COLOR), (synth_by_class[c], SYNTH_COLOR)]):
                ax = axes[r, j * n + k]
                if k < len(data):
                    ax.plot(TIME_S, data[k], color=col, lw=1)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_ylim(-0.05, 1.05)
                if r == 0 and k == 0:
                    ax.set_title("Réels →" if j == 0 else "Synthétiques →", loc="left", fontsize=10)
        axes[r, 0].set_ylabel(c, rotation=0, labelpad=12, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_mean_std(real_by_class, synth_by_class=None, path=None):
    classes = list(synth_by_class or real_by_class)
    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 2.8), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], classes):
        series = [(real_by_class[c], REAL_COLOR, "réel")]
        if synth_by_class is not None:
            series.append((synth_by_class[c], SYNTH_COLOR, "synthétique"))
        for data, col, lab in series:
            m, s = data.mean(0), data.std(0)
            ax.plot(TIME_S, m, color=col, lw=1.6, label=lab)
            ax.fill_between(TIME_S, m - s, m + s, color=col, alpha=0.18)
        ax.set_title(c)
        ax.set_xlabel("temps (s)")
    axes[0, 0].set_ylabel("amplitude normalisée")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Forme moyenne ± 1 écart-type par classe")
    fig.tight_layout()
    return _save(fig, path)


def plot_acf(acf_real: dict, acf_synth: dict, path=None):
    classes = list(acf_synth)
    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 2.6), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], classes):
        lags = np.arange(len(acf_real[c]))
        ax.plot(lags, acf_real[c], color=REAL_COLOR, label="réel")
        ax.plot(lags, acf_synth[c], color=SYNTH_COLOR, ls="--", label="synthétique")
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_title(c)
        ax.set_xlabel("décalage (échantillons)")
    axes[0, 0].set_ylabel("autocorrélation moyenne")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return _save(fig, path)


def plot_trajectory(snaps: list[tuple[int, np.ndarray]], label: str, path=None):
    """Débruitage d'un même battement : de x_T (bruit) à x_0. snaps : [(t, signal (187,))]."""
    n = len(snaps)
    fig, axes = plt.subplots(1, n, figsize=(1.9 * n, 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (t, x) in zip(axes, snaps):
        ax.plot(TIME_S, x, color=SYNTH_COLOR if t == 0 else "#555", lw=0.9)
        ax.set_title(f"t = {t}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylim(-1.6, 1.6)
    fig.suptitle(f"Génération par débruitage — classe {label}", y=1.04)
    fig.tight_layout()
    return _save(fig, path)


def plot_nearest_neighbours(synth: np.ndarray, nn_real: np.ndarray, dists: np.ndarray, labels: list[str], path=None):
    n = len(synth)
    ncols = (n + 1) // 2
    fig, axes = plt.subplots(2, ncols, figsize=(2.6 * ncols, 4.4), sharey=True, squeeze=False)
    for k in range(2 * ncols):
        ax = axes[k % 2, k // 2]
        ax.set_xticks([]); ax.set_yticks([])
        if k >= n:
            ax.axis("off")
            continue
        ax.plot(TIME_S, nn_real[k], color=REAL_COLOR, lw=1.4, label="plus proche réel (train)")
        ax.plot(TIME_S, synth[k], color=SYNTH_COLOR, lw=1.0, label="synthétique")
        ax.set_title(f"{labels[k]}  d = {dists[k]:.2f}", fontsize=9)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Plus proche voisin dans le train de chaque battement synthétique (le modèle recopie-t-il ?)")
    fig.tight_layout()
    return _save(fig, path)


def plot_dcr_hist(dcr_synth: np.ndarray, dcr_ref: np.ndarray, path=None):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bins = np.linspace(0, max(np.percentile(dcr_synth, 99), np.percentile(dcr_ref, 99)), 50)
    ax.hist(dcr_ref, bins=bins, alpha=0.55, color=REAL_COLOR, density=True, label="test réel → train")
    ax.hist(dcr_synth, bins=bins, alpha=0.55, color=SYNTH_COLOR, density=True, label="synthétique → train")
    ax.set_xlabel("distance au plus proche voisin du train (L2)")
    ax.set_ylabel("densité")
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, path)


def plot_loss(history: list[dict], path=None):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(ep, [h["train_loss"] for h in history], label="train", color=REAL_COLOR)
    ax.plot(ep, [h["val_loss"] for h in history], label="validation (EMA)", color=SYNTH_COLOR)
    ax.set_xlabel("époque")
    ax.set_ylabel("MSE sur le bruit (L_simple)")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path=None):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("prédit"); ax.set_ylabel("vrai")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def plot_tradeoff(rows: list[dict], x_key: str, y_keys: list[tuple[str, str]], xlabel: str, path=None, logx=False):
    fig, axes = plt.subplots(1, len(y_keys), figsize=(3.6 * len(y_keys), 3.0), squeeze=False)
    xs = [r[x_key] for r in rows]
    for ax, (k, lab) in zip(axes[0], y_keys):
        ax.plot(xs, [r[k] for r in rows], "o-", color=SYNTH_COLOR)
        ax.set_xlabel(xlabel)
        ax.set_title(lab, fontsize=10)
        ax.grid(alpha=0.3)
        if logx:
            ax.set_xscale("log")
    fig.tight_layout()
    return _save(fig, path)


def plot_class_distribution(counts: dict[str, dict[str, int]], path=None):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    splits = list(counts)
    classes = list(next(iter(counts.values())))
    w = 0.8 / len(splits)
    for i, s in enumerate(splits):
        vals = [counts[s][c] for c in classes]
        bars = ax.bar(np.arange(len(classes)) + i * w, vals, w, label=s)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(classes)) + w * (len(splits) - 1) / 2, classes)
    ax.set_yscale("log")
    ax.set_ylabel("nombre de battements (échelle log)")
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, path)

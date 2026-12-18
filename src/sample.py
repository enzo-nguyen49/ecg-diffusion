"""Génération de nouveaux battements à partir des poids entraînés.

    python -m src.sample --ckpt runs/default/checkpoints/ema.pt --classes F V --n 16 --guidance 1 \
        --method ddim --steps 100 --seed 0 --out results/samples

Produit : un .npz (signaux 187 points dans [0,1] + étiquettes), un .csv au format MIT-BIH,
une grille de battements et une figure du débruitage pas à pas.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .checkpoint import load_generator
from .data import from_model_space
from .diffusion import generate
from .plots import plot_beat_grid, plot_trajectory
from .utils import get_device


def denoising_trajectory(model, diffusion, class_idx: int, seq_len: int, device, method="ddpm", steps=1000,
                         guidance=2.0, seed=0, n_snapshots=8):
    """Instantanés x_t d'UN battement, du bruit pur à x_0 (dans l'espace du modèle [-1, 1])."""
    gen = torch.Generator(device=device).manual_seed(seed)
    y = torch.tensor([class_idx], device=device)
    _, snaps = diffusion.sample(model, y, seq_len, method, steps, guidance, generator=gen, n_snapshots=n_snapshots)
    return [(t, x[0, 0, :187].numpy()) for t, x in snaps]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/default/checkpoints/ema.pt")
    p.add_argument("--classes", nargs="+", default=None, help="ex. N S V F Q (défaut : toutes)")
    p.add_argument("--n", type=int, default=12, help="battements par classe")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--method", choices=["ddim", "ddpm"], default="ddim")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/samples")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    device = get_device(a.device)
    model, diffusion, cfg, info = load_generator(a.ckpt, device)
    names = info["class_names"]
    classes = a.classes or names
    idx = [names.index(c) for c in classes]
    labels = np.repeat(idx, a.n)
    x = generate(model, diffusion, labels, cfg["data"]["seq_len"], device, a.method, a.steps, a.guidance, seed=a.seed)
    x = from_model_space(x.numpy())

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.method}{a.steps}_w{a.guidance:g}_seed{a.seed}"
    np.savez_compressed(out / f"samples_{tag}.npz", x=x, y=labels, class_names=np.array(names))
    pd.DataFrame(np.concatenate([x, labels[:, None]], 1)).to_csv(out / f"samples_{tag}.csv", header=False,
                                                               index=False, float_format="%.5f")
    plot_beat_grid({names[c]: x[labels == c] for c in idx}, out / f"grid_{tag}.png", min(a.n, 8),
                   title=f"Battements synthétiques ({a.method.upper()} {a.steps} pas, w={a.guidance:g})")
    traj = denoising_trajectory(model, diffusion, idx[0], cfg["data"]["seq_len"], device, a.method, a.steps,
                                a.guidance, a.seed)
    plot_trajectory(traj, names[idx[0]], out / f"denoising_{names[idx[0]]}_{tag}.png")
    print(f"{len(x)} battements écrits dans {out}")


if __name__ == "__main__":
    main()

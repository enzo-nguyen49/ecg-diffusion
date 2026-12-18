"""Sauvegarde / chargement des poids (EMA) avec tout ce qu'il faut pour générer : config et statistiques réelles."""
from __future__ import annotations

from pathlib import Path

import torch

from .diffusion import build_diffusion
from .model import build_model


def save_ema_checkpoint(path: str | Path, ema_model: torch.nn.Module, cfg: dict, class_names: list[str],
                        real_stats: dict, epoch: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": ema_model.state_dict(),
        "config": cfg,
        "class_names": class_names,
        "real_stats": real_stats,  # moyenne / écart-type réels par classe, pour l'app
        "epoch": epoch,
    }, path)


def load_generator(path: str | Path, device: torch.device):
    """Renvoie (model, diffusion, cfg, info) prêts pour la génération."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    n_classes = len(ckpt["class_names"])
    model = build_model(cfg, n_classes).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    diffusion = build_diffusion(cfg, n_classes).to(device)
    info = {k: ckpt.get(k) for k in ("class_names", "real_stats", "epoch")}
    return model, diffusion, cfg, info

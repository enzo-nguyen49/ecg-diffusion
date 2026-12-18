"""Entraînement du DDPM conditionnel sur les battements MIT-BIH.

    python -m src.train --config configs/default.yaml --data_dir data/heartbeat

Sorties dans training.out_dir (par défaut runs/default) :
    config.yaml            configuration complète + graine + ressources utilisées
    history.csv / .json    pertes train / validation par époque
    loss.png               courbes de perte
    previews/epoch_XXX.png battements générés pendant l'entraînement
    checkpoints/ema.pt     poids EMA (à utiliser pour générer, ~ quelques Mo)
    checkpoints/last.pt    état complet pour reprendre l'entraînement (--resume)
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .checkpoint import save_ema_checkpoint
from .data import CLASS_NAMES, NUM_CLASSES, class_counts, from_model_space, load_splits, to_model_space
from .diffusion import build_diffusion, generate
from .model import build_model
from .plots import plot_beat_grid, plot_loss
from .utils import count_parameters, environment_info, get_device, load_config, save_json, save_yaml, set_seed


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def make_sampler(y: np.ndarray, mode: str, seed: int):
    """'none' : distribution naturelle ; 'sqrt' : poids ∝ 1/sqrt(effectif) -> classes rares vues plus souvent."""
    if mode == "none":
        return None
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    if mode == "sqrt":
        w_class = 1.0 / np.sqrt(np.maximum(counts, 1))
    elif mode == "balanced":
        w_class = 1.0 / np.maximum(counts, 1)
    else:
        raise ValueError(mode)
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w_class[y]), num_samples=len(y), replacement=True, generator=g)


@torch.no_grad()
def validation_loss(diffusion, model, x_val, y_val, device, p_uncond, batch_size=1024, seed=1234) -> float:
    """Perte sur la validation avec des t et des bruits FIXÉS -> comparable d'une époque à l'autre."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    tot, n = 0.0, 0
    for s in range(0, len(x_val), batch_size):
        xb = x_val[s:s + batch_size].to(device)
        yb = y_val[s:s + batch_size].to(device)
        loss = diffusion.training_loss(model, xb, yb, p_uncond=0.0, generator=gen)
        tot += loss.item() * len(xb)
        n += len(xb)
    return tot / max(n, 1)


def real_class_stats(x01: np.ndarray, y: np.ndarray) -> dict:
    return {CLASS_NAMES[c]: {"mean": x01[y == c].mean(0).tolist(), "std": x01[y == c].std(0).tolist(),
                             "count": int((y == c).sum())} for c in range(NUM_CLASSES) if (y == c).any()}


def preview(model, diffusion, seq_len, device, path, seed, n_per_class=6):
    labels = np.repeat(np.arange(NUM_CLASSES), n_per_class)
    x = from_model_space(generate(model, diffusion, labels, seq_len, device, "ddim", 50, guidance=1.0, seed=seed).numpy())
    plot_beat_grid({CLASS_NAMES[c]: x[labels == c] for c in range(NUM_CLASSES)}, path, n_per_class)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--data_dir", default=None, help="dossier contenant mitbih_train.csv / mitbih_test.csv")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true", help="reprend depuis out_dir/checkpoints/last.pt")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    if a.data_dir:
        cfg["data"]["data_dir"] = a.data_dir
    if a.out_dir:
        cfg["training"]["out_dir"] = a.out_dir
    if a.epochs:
        cfg["training"]["epochs"] = a.epochs
    tc, dc = cfg["training"], cfg["data"]
    seed = cfg["seed"]
    set_seed(seed)
    device = get_device(a.device)
    out = Path(tc["out_dir"])
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- données
    splits = load_splits(dc["data_dir"], dc["val_fraction"], seed, dc.get("max_train_per_class"))
    seq_len = dc["seq_len"]
    print("train :", class_counts(splits.y_train))
    print("val   :", class_counts(splits.y_val))
    x_tr = torch.from_numpy(to_model_space(splits.x_train, seq_len))
    y_tr = torch.from_numpy(splits.y_train)
    x_val = torch.from_numpy(to_model_space(splits.x_val, seq_len))
    y_val = torch.from_numpy(splits.y_val)
    sampler = make_sampler(splits.y_train, tc.get("sampler", "none"), seed)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=tc["batch_size"], sampler=sampler,
                        shuffle=sampler is None, drop_last=True, num_workers=tc.get("num_workers", 0),
                        pin_memory=device.type == "cuda", generator=g)

    # ---------------------------------------------------------------- modèle
    model = build_model(cfg, NUM_CLASSES).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diffusion = build_diffusion(cfg, NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    warmup = tc.get("warmup_steps", 0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warmup, 1)))
    use_amp = device.type == "cuda" and tc.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_params = count_parameters(model)
    print(f"U-Net 1D : {n_params / 1e6:.2f} M paramètres — appareil : {device}")

    start_epoch, history, step = 1, [], 0
    if a.resume and (out / "checkpoints" / "last.pt").exists():
        st = torch.load(out / "checkpoints" / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_epoch, history, step = st["epoch"] + 1, st["history"], st["step"]
        print(f"reprise à l'époque {start_epoch}")

    run_info = {"config": cfg, "n_parameters": n_params, "environment": environment_info(device),
                "train_counts": class_counts(splits.y_train), "val_counts": class_counts(splits.y_val)}
    save_yaml(run_info, out / "config.yaml")
    stats = real_class_stats(splits.x_train, splits.y_train)

    # ---------------------------------------------------------------- boucle
    t_start = time.time()
    for epoch in range(start_epoch, tc["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = diffusion.training_loss(model, xb, yb, p_uncond=tc["p_uncond"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema_update(ema, model, tc["ema_decay"] if step > warmup else 0.0)
            losses.append(loss.item())
            step += 1
        val = validation_loss(diffusion, ema, x_val, y_val, device, tc["p_uncond"])
        rec = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)), "val_loss": val,
               "lr": sched.get_last_lr()[0], "epoch_time_s": time.time() - t0}
        history.append(rec)
        print(f"époque {epoch:3d}/{tc['epochs']} | train {rec['train_loss']:.4f} | val {val:.4f} | "
              f"{rec['epoch_time_s']:.0f}s")

        pe = tc.get("preview_every", 0)
        if pe and (epoch % pe == 0 or epoch == tc["epochs"]):
            preview(ema, diffusion, seq_len, device, out / "previews" / f"epoch_{epoch:03d}.png", seed)
        save_ema_checkpoint(out / "checkpoints" / "ema.pt", ema, cfg, CLASS_NAMES, stats, epoch)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "history": history, "step": step},
                   out / "checkpoints" / "last.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        plot_loss(history, out / "loss.png")

    run_info["total_training_time_min"] = round((time.time() - t_start) / 60, 2)
    run_info["final"] = history[-1] if history else None
    save_yaml(run_info, out / "config.yaml")
    save_json(history, out / "history.json")
    print(f"Terminé en {run_info['total_training_time_min']} min. Poids : {out / 'checkpoints' / 'ema.pt'}")


if __name__ == "__main__":
    main()

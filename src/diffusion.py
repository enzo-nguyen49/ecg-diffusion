"""Processus de diffusion gaussien (DDPM, Ho et al. 2020), échantillonneur DDIM et guidage classifier-free.

Notations (identiques au cours et au papier) :
    beta_t            : variance du bruit ajouté au pas t (calendrier linéaire 1e-4 -> 0.02, T = 1000)
    alpha_t = 1 - beta_t,    alpha_bar_t = prod_{s<=t} alpha_s
    Processus direct  : q(x_t | x_0) = N( sqrt(alpha_bar_t) x_0 , (1 - alpha_bar_t) I )
                        x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps
    Perte simplifiée  : L_simple = E_{t, x_0, eps} || eps - eps_theta(x_t, t, y) ||^2
    Pas inverse (Alg. 2 de Ho et al.) :
        x_{t-1} = 1/sqrt(alpha_t) * ( x_t - beta_t / sqrt(1 - alpha_bar_t) * eps_theta ) + sigma_t z

Guidage classifier-free (Ho & Salimans, 2022) : le même réseau apprend eps(x_t, t, y) et eps(x_t, t, ∅)
(la classe est remplacée par le token nul avec une probabilité p_uncond). À la génération :
        eps_guidé = (1 + w) * eps(x_t, t, y) - w * eps(x_t, t, ∅)
w = 0 : modèle conditionnel simple ;  w > 0 : classe plus marquée mais diversité réduite.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_beta_schedule(kind: str, T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    if kind == "linear":
        return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    if kind == "cosine":  # Nichol & Dhariwal (2021)
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        return torch.clip(1 - abar[1:] / abar[:-1], 0, 0.999)
    raise ValueError(f"calendrier inconnu : {kind}")


def _extract(a: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
    return a.gather(0, t).float().view(-1, *([1] * (ndim - 1)))


class GaussianDiffusion(nn.Module):
    def __init__(self, timesteps: int = 1000, beta_schedule: str = "linear",
                 beta_start: float = 1e-4, beta_end: float = 0.02, num_classes: int = 5):
        super().__init__()
        self.T = timesteps
        self.num_classes = num_classes
        self.null_class = num_classes
        betas = make_beta_schedule(beta_schedule, timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, 0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        reg = lambda name, v: self.register_buffer(name, v.float(), persistent=False)
        reg("betas", betas)
        reg("alphas", alphas)
        reg("alpha_bar", abar)
        reg("alpha_bar_prev", abar_prev)
        reg("sqrt_alpha_bar", abar.sqrt())
        reg("sqrt_one_minus_alpha_bar", (1 - abar).sqrt())
        # Postérieure q(x_{t-1} | x_t, x_0) : utilisée quand on « clippe » x_0 prédit dans [-1, 1]
        reg("post_coef_x0", betas * abar_prev.sqrt() / (1 - abar))
        reg("post_coef_xt", (1 - abar_prev) * alphas.sqrt() / (1 - abar))
        reg("post_var", betas * (1 - abar_prev) / (1 - abar))

    # ------------------------------------------------------------------ processus direct
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (_extract(self.sqrt_alpha_bar, t, x0.ndim) * x0
                + _extract(self.sqrt_one_minus_alpha_bar, t, x0.ndim) * noise)

    # ------------------------------------------------------------------ entraînement
    def training_loss(self, model: nn.Module, x0: torch.Tensor, y: torch.Tensor, p_uncond: float = 0.1,
                      generator: torch.Generator | None = None) -> torch.Tensor:
        b = x0.shape[0]
        t = torch.randint(0, self.T, (b,), device=x0.device, generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        if p_uncond > 0:  # on « oublie » la classe une fois sur dix -> modèle non conditionnel gratuit
            drop = torch.rand(b, device=x0.device, generator=generator) < p_uncond
            y = torch.where(drop, torch.full_like(y, self.null_class), y)
        x_t = self.q_sample(x0, t, noise)
        return F.mse_loss(model(x_t, t, y), noise)

    # ------------------------------------------------------------------ prédiction guidée
    def predict_eps(self, model: nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor,
                    guidance: float) -> torch.Tensor:
        if guidance == 0:
            return model(x, t, y)
        y_null = torch.full_like(y, self.null_class)
        eps_c, eps_u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, y_null])).chunk(2)
        return (1 + guidance) * eps_c - guidance * eps_u

    def _x0_from_eps(self, x: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return (x - _extract(self.sqrt_one_minus_alpha_bar, t, x.ndim) * eps) / _extract(self.sqrt_alpha_bar, t, x.ndim)

    # ------------------------------------------------------------------ échantillonnage DDPM (1000 pas)
    @torch.no_grad()
    def ddpm_sample(self, model: nn.Module, y: torch.Tensor, shape: tuple, guidance: float = 0.0,
                    clip_x0: bool = True, generator: torch.Generator | None = None,
                    n_snapshots: int = 0, progress: Callable | None = None):
        """Algorithme 2 de Ho et al. avec sigma_t^2 = beta_t. Renvoie (x_0, instantanés)."""
        device = y.device
        x = torch.randn(shape, device=device, generator=generator)
        snaps, snap_at = [], _snapshot_steps(list(range(self.T - 1, -1, -1)), n_snapshots)
        iterator = range(self.T - 1, -1, -1)
        for i in (progress(iterator) if progress else iterator):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = self.predict_eps(model, x, t, y, guidance)
            if clip_x0:
                x0 = self._x0_from_eps(x, t, eps).clamp(-1, 1)
                mean = _extract(self.post_coef_x0, t, x.ndim) * x0 + _extract(self.post_coef_xt, t, x.ndim) * x
            else:
                mean = (x - _extract(self.betas, t, x.ndim) / _extract(self.sqrt_one_minus_alpha_bar, t, x.ndim) * eps) \
                    / _extract(self.alphas, t, x.ndim).sqrt()
            if i > 0:
                z = torch.randn(shape, device=device, generator=generator)
                x = mean + _extract(self.betas, t, x.ndim).sqrt() * z
            else:
                x = mean
            if i in snap_at:
                snaps.append((i, x.detach().cpu()))
        return x.clamp(-1, 1), snaps

    # ------------------------------------------------------------------ échantillonnage DDIM (rapide)
    @torch.no_grad()
    def ddim_sample(self, model: nn.Module, y: torch.Tensor, shape: tuple, steps: int = 100,
                    guidance: float = 0.0, eta: float = 0.0, generator: torch.Generator | None = None,
                    n_snapshots: int = 0, progress: Callable | None = None):
        """DDIM (Song et al. 2021) : même réseau, sous-suite de `steps` instants. eta=0 -> déterministe."""
        device = y.device
        ts = torch.linspace(self.T - 1, 0, steps, device=device).round().long().unique_consecutive().tolist()
        x = torch.randn(shape, device=device, generator=generator)
        snaps, snap_at = [], _snapshot_steps(ts, n_snapshots)
        pairs = list(zip(ts, ts[1:] + [-1]))
        for i, j in (progress(pairs) if progress else pairs):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = self.predict_eps(model, x, t, y, guidance)
            abar_t = self.alpha_bar[i]
            abar_prev = self.alpha_bar[j] if j >= 0 else torch.tensor(1.0, device=device)
            x0 = self._x0_from_eps(x, t, eps).clamp(-1, 1)
            eps = (x - abar_t.sqrt() * x0) / (1 - abar_t).sqrt()  # bruit cohérent avec x0 clippé
            sigma = eta * ((1 - abar_prev) / (1 - abar_t) * (1 - abar_t / abar_prev)).sqrt()
            x = abar_prev.sqrt() * x0 + (1 - abar_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and j >= 0:
                x = x + sigma * torch.randn(shape, device=device, generator=generator)
            if i in snap_at:
                snaps.append((i, x.detach().cpu()))
        return x.clamp(-1, 1), snaps

    @torch.no_grad()
    def sample(self, model: nn.Module, y: torch.Tensor, seq_len: int, method: str = "ddim", steps: int = 100,
               guidance: float = 0.0, generator: torch.Generator | None = None, n_snapshots: int = 0,
               progress: Callable | None = None):
        shape = (y.shape[0], 1, seq_len)
        if method == "ddpm" or steps >= self.T:
            return self.ddpm_sample(model, y, shape, guidance, generator=generator,
                                    n_snapshots=n_snapshots, progress=progress)
        return self.ddim_sample(model, y, shape, steps, guidance, generator=generator,
                                n_snapshots=n_snapshots, progress=progress)


def _snapshot_steps(ts: list[int], n: int) -> set[int]:
    """Choisit n instants à montrer, plus serrés vers t = 0 : c'est en fin de débruitage que la forme apparaît."""
    if n <= 0:
        return set()
    t_max = max(ts)
    targets = [round(t_max * (1 - k / (n - 1)) ** 2) for k in range(n)] if n > 1 else [0]
    arr = torch.tensor(ts)
    return {int(arr[(arr - tg).abs().argmin()]) for tg in targets}


def build_diffusion(cfg: dict, num_classes: int) -> GaussianDiffusion:
    d = cfg["diffusion"]
    return GaussianDiffusion(d["timesteps"], d.get("beta_schedule", "linear"),
                             d.get("beta_start", 1e-4), d.get("beta_end", 0.02), num_classes)


@torch.no_grad()
def generate(model: nn.Module, diffusion: GaussianDiffusion, labels, seq_len: int, device: torch.device,
             method: str = "ddim", steps: int = 100, guidance: float = 0.0, batch_size: int = 1024,
             seed: int = 0, progress: Callable | None = None):
    """Génère un battement par étiquette de `labels`, par lots. Renvoie un tenseur CPU (n, 1, seq_len) dans [-1, 1]."""
    labels = torch.as_tensor(labels, dtype=torch.long)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    model.eval()
    for start in range(0, len(labels), batch_size):
        y = labels[start:start + batch_size].to(device)
        x, _ = diffusion.sample(model, y, seq_len, method, steps, guidance, generator=gen)
        out.append(x.cpu())
        if progress:
            progress(min(start + batch_size, len(labels)), len(labels))
    return torch.cat(out) if out else torch.empty(0, 1, seq_len)

"""Mesures quantitatives pour séries temporelles générées (cf. guide : distributions, autocorrélations,
distances statistiques, plus proches voisins). Toutes les fonctions prennent des signaux (n, 187) dans [0, 1]."""
from __future__ import annotations

import numpy as np
import torch
from scipy import linalg


def effective_length(x01: np.ndarray, eps: float = 0.03) -> np.ndarray:
    """Longueur utile d'un battement = dernier point au-dessus de eps (le reste est du remplissage).
    Les zéros de remplissage réels sont exacts, mais un battement généré garde un petit bruit résiduel
    (~0,02) dans cette zone : un seuil de 0,03 évite de compter ce bruit comme du signal
    (il ne change la longueur moyenne réelle que de 0,6 point)."""
    nz = x01 > eps
    rev = np.argmax(nz[:, ::-1], axis=1)
    return np.where(nz.any(1), x01.shape[1] - rev, 0)


def mean_autocorrelation(x01: np.ndarray, max_lag: int = 60) -> np.ndarray:
    """Autocorrélation moyenne (signal centré par battement) pour les décalages 0..max_lag."""
    x = x01 - x01.mean(1, keepdims=True)
    var = (x ** 2).sum(1) + 1e-8
    acf = np.stack([(x[:, : x.shape[1] - k] * x[:, k:]).sum(1) / var for k in range(max_lag + 1)], 1)
    return acf.mean(0)


@torch.no_grad()
def nearest_neighbour(query: np.ndarray, ref: np.ndarray, device=None, batch: int = 1024):
    """Distance euclidienne au plus proche voisin de `ref` pour chaque ligne de `query`. Renvoie (dist, indices)."""
    device = device or torch.device("cpu")
    r = torch.from_numpy(ref).to(device)
    d_out, i_out = [], []
    for s in range(0, len(query), batch):
        q = torch.from_numpy(query[s:s + batch]).to(device)
        d = torch.cdist(q, r)
        v, i = d.min(1)
        d_out.append(v.cpu().numpy()); i_out.append(i.cpu().numpy())
    return np.concatenate(d_out), np.concatenate(i_out)


def mean_pairwise_distance(x: np.ndarray, max_n: int = 1000, seed: int = 0) -> float:
    """Diversité intra-classe : distance L2 moyenne entre deux battements tirés au hasard."""
    rng = np.random.default_rng(seed)
    if len(x) > max_n:
        x = x[rng.choice(len(x), max_n, replace=False)]
    if len(x) < 2:
        return float("nan")
    d = torch.cdist(torch.from_numpy(x), torch.from_numpy(x)).numpy()
    return float(d[np.triu_indices(len(x), 1)].mean())


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    """Distance de Fréchet entre deux gaussiennes ajustées sur des caractéristiques (même formule que la FID)."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):  # anciennes versions de SciPy
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))

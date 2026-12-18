"""Petit CNN 1D de classification des battements. Il ne sert QU'À ÉVALUER le modèle génératif :
    - fidélité de classe : un classifieur entraîné sur du réel reconnaît-il la classe demandée ?
    - distance de Fréchet : comparaison des distributions dans l'espace de ses caractéristiques ;
    - utilité : Train-on-Synthetic-Test-on-Real (TSTR) et augmentation des classes rares.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset


class ECGClassifier(nn.Module):
    def __init__(self, num_classes: int = 5, width: int = 32):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(),
                                 nn.Conv1d(o, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))

        self.features = nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(4 * width, num_classes))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _t(x01: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x01, dtype=np.float32))[:, None, :]


def train_classifier(x01: np.ndarray, y: np.ndarray, device: torch.device, epochs: int = 10, seed: int = 0,
                     batch_size: int = 256, lr: float = 1e-3, num_classes: int = 5, verbose: bool = False) -> ECGClassifier:
    """Entraînement simple (Adam, entropie croisée non pondérée), mêmes réglages pour toutes les variantes
    afin que seule la composition du jeu d'entraînement change."""
    torch.manual_seed(seed)
    model = ECGClassifier(num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(_t(x01), torch.as_tensor(y, dtype=torch.long)), batch_size=batch_size,
                        shuffle=True, generator=g, drop_last=len(y) > batch_size)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        if verbose:
            print(f"  classifieur époque {ep + 1}/{epochs} perte {tot / len(y):.4f}")
    return model.eval()


@torch.no_grad()
def predict(model: ECGClassifier, x01: np.ndarray, device: torch.device, batch_size: int = 2048):
    model.eval()
    preds, feats = [], []
    for s in range(0, len(x01), batch_size):
        xb = _t(x01[s:s + batch_size]).to(device)
        f = model.embed(xb)
        preds.append(model.head(f).argmax(1).cpu().numpy())
        feats.append(f.cpu().numpy())
    return np.concatenate(preds), np.concatenate(feats)


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_per_class": {c: float(v) for c, v in zip(class_names, per_class)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }

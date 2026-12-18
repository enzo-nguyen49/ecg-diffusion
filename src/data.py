"""Chargement et préparation du dataset Kaggle « ECG Heartbeat Categorization » (MIT-BIH).

Format des fichiers `mitbih_train.csv` / `mitbih_test.csv` :
    - pas d'en-tête, 188 colonnes ;
    - colonnes 0..186 : un battement échantillonné à 125 Hz, amplitudes déjà normalisées dans [0, 1],
      complété par des zéros à la fin ;
    - colonne 187 : la classe (0=N, 1=S, 2=V, 3=F, 4=Q).

Choix de préparation (justifiés dans le README) :
    1. On garde la séparation train / test fournie. Le jeu de test n'est JAMAIS utilisé pour
       entraîner le modèle génératif ni pour régler ses hyperparamètres : il sert seulement à l'évaluation.
    2. Un jeu de validation stratifié est extrait du train (suivi de la perte, sélection).
    3. Le signal est complété de 187 à 192 points (divisible par 4 pour le U-Net), avec des zéros,
       comme le remplissage d'origine.
    4. Il est ramené de [0, 1] à [-1, 1], l'échelle attendue par un DDPM (comme les images chez Ho et al.).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_LEN = 187
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_DESCRIPTIONS = {
    "N": "Battement normal (et blocs de branche)",
    "S": "Battement ectopique supraventriculaire",
    "V": "Battement ectopique ventriculaire",
    "F": "Battement de fusion (ventriculaire + normal)",
    "Q": "Battement non classable / stimulé (pacemaker)",
}
NUM_CLASSES = len(CLASS_NAMES)


@dataclass
class ECGSplits:
    x_train: np.ndarray  # (n, 187) float32 dans [0, 1]
    y_train: np.ndarray  # (n,) int64
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def find_csv(data_dir: str | Path, name: str) -> Path:
    """Cherche un fichier (ex. mitbih_train.csv) dans data_dir et ses sous-dossiers (pratique sur Kaggle)."""
    data_dir = Path(data_dir)
    direct = data_dir / name
    if direct.exists():
        return direct
    matches = sorted(data_dir.rglob(name))
    if not matches:
        raise FileNotFoundError(
            f"{name} introuvable dans {data_dir}. Téléchargez le dataset avec scripts/download_data.sh "
            "ou indiquez le bon dossier avec --data_dir."
        )
    return matches[0]


def read_mitbih_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path, header=None)
    if df.shape[1] != RAW_LEN + 1:
        raise ValueError(f"{path} : {df.shape[1]} colonnes au lieu de {RAW_LEN + 1}")
    x = df.iloc[:, :RAW_LEN].to_numpy(dtype=np.float32)
    y = df.iloc[:, RAW_LEN].to_numpy().astype(np.int64)
    return x, y


def stratified_split(y: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie (indices_garde, indices_extraits), stratifiés par classe."""
    rng = np.random.default_rng(seed)
    keep, held = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        n_held = int(round(len(idx) * fraction))
        held.append(idx[:n_held])
        keep.append(idx[n_held:])
    return np.sort(np.concatenate(keep)), np.sort(np.concatenate(held))


def subsample_per_class(y: np.ndarray, max_per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        out.append(idx)
    return np.sort(np.concatenate(out))


def load_splits(data_dir: str | Path, val_fraction: float = 0.1, seed: int = 42,
                max_train_per_class: int | None = None) -> ECGSplits:
    x_tr, y_tr = read_mitbih_csv(find_csv(data_dir, "mitbih_train.csv"))
    x_te, y_te = read_mitbih_csv(find_csv(data_dir, "mitbih_test.csv"))
    # La validation est extraite AVANT tout sous-échantillonnage, uniquement depuis le train.
    keep, held = stratified_split(y_tr, val_fraction, seed)
    x_val, y_val = x_tr[held], y_tr[held]
    x_tr, y_tr = x_tr[keep], y_tr[keep]
    if max_train_per_class:
        sel = subsample_per_class(y_tr, max_train_per_class, seed)
        x_tr, y_tr = x_tr[sel], y_tr[sel]
    return ECGSplits(x_tr, y_tr, x_val, y_val, x_te, y_te)


def to_model_space(x01: np.ndarray, seq_len: int = 192) -> np.ndarray:
    """[0,1] de longueur 187  ->  [-1,1] de longueur seq_len, forme (n, 1, seq_len)."""
    pad = seq_len - x01.shape[-1]
    if pad < 0:
        raise ValueError("seq_len doit être >= 187")
    x = np.pad(x01, ((0, 0), (0, pad)), constant_values=0.0)
    return (x * 2.0 - 1.0).astype(np.float32)[:, None, :]


def from_model_space(x: np.ndarray) -> np.ndarray:
    """[-1,1] (n, 1, L)  ->  [0,1] (n, 187)."""
    x = np.asarray(x)
    if x.ndim == 3:
        x = x[:, 0, :]
    return np.clip((x[:, :RAW_LEN] + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)


def class_counts(y: np.ndarray) -> dict[str, int]:
    return {CLASS_NAMES[c]: int((y == c).sum()) for c in range(NUM_CLASSES)}


# --------------------------------------------------------------------------------------------
# Données factices : servent UNIQUEMENT à tester que le code tourne sans télécharger Kaggle.
# Elles imitent grossièrement le format (P-QRS-T, normalisation [0,1], remplissage par zéros).
# --------------------------------------------------------------------------------------------
def _fake_beat(rng: np.random.Generator, c: int) -> np.ndarray:
    t = np.arange(RAW_LEN, dtype=np.float32)
    length = int(rng.integers(110, RAW_LEN))
    g = lambda mu, sig, amp: amp * np.exp(-0.5 * ((t - mu) / sig) ** 2)
    r_pos = rng.normal(6, 1)  # MIT-BIH : le battement commence près du pic R
    qrs_w = {0: 2.5, 1: 2.5, 2: 7.0, 3: 4.5, 4: 5.0}[c]
    p_amp = {0: 0.10, 1: 0.0, 2: 0.0, 3: 0.05, 4: 0.03}[c]
    t_amp = {0: 0.25, 1: 0.22, 2: -0.25, 3: 0.10, 4: 0.18}[c]
    sig = g(r_pos, qrs_w, 1.0) + g(r_pos + 12, 3, -0.15) + g(rng.normal(55, 6), 10, t_amp)
    sig += g(length - rng.normal(25, 4), 6, p_amp)
    if c == 1:  # S : battement prématuré -> plus court
        length = int(length * 0.75)
    if c == 4:  # Q : spike de stimulateur
        sig += g(r_pos - 4, 0.8, 0.6)
    sig += rng.normal(0, 0.015, RAW_LEN)
    sig[length:] = 0
    sig = sig - sig[:length].min()
    sig[:length] /= max(sig[:length].max(), 1e-6)
    sig[length:] = 0
    return sig.astype(np.float32)


def make_fake_dataset(out_dir: str | Path, n_train: int = 6000, n_test: int = 1500, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    probs = np.array([0.83, 0.025, 0.066, 0.007, 0.072])  # déséquilibre proche de MIT-BIH
    probs /= probs.sum()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, n in [("mitbih_train.csv", n_train), ("mitbih_test.csv", n_test)]:
        y = rng.choice(NUM_CLASSES, size=n, p=probs)
        y[:NUM_CLASSES * 30] = np.repeat(np.arange(NUM_CLASSES), 30)  # au moins 30 exemples par classe
        x = np.stack([_fake_beat(rng, int(c)) for c in y])
        df = pd.DataFrame(np.concatenate([x, y[:, None].astype(np.float32)], axis=1))
        df.to_csv(out_dir / name, header=False, index=False, float_format="%.6f")
    print(f"Données FACTICES écrites dans {out_dir} (à n'utiliser que pour les tests).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Outils dataset")
    p.add_argument("--make-fake", metavar="DIR", help="écrit un faux dataset au format MIT-BIH")
    p.add_argument("--summary", metavar="DIR", help="affiche la taille et la répartition des classes")
    a = p.parse_args()
    if a.make_fake:
        make_fake_dataset(a.make_fake)
    if a.summary:
        s = load_splits(a.summary)
        for split in ["train", "val", "test"]:
            y = getattr(s, f"y_{split}")
            print(split, len(y), class_counts(y))

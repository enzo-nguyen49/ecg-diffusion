# Résultats d'évaluation (générés automatiquement par `src/evaluate.py`)

Checkpoint : `runs/cpu_small/checkpoints/ema.pt` (époque 60)

Classifieur de référence (réel → test réel) : macro-F1 = 0.897

## Réglage principal — métriques par classe

Réglage : {'method': 'ddim', 'steps': 100, 'guidance': 1.0}, 233.3 ms / battement

| Classe | Cohérence ↑ | Fréchet ↓ | RMSE moyenne ↓ | RMSE ACF ↓ | Diversité / réel | DCR / réel | Quasi-copies | Longueur synth. / réelle |
|---|---|---|---|---|---|---|---|---|
| N | 0.990 | 1.38 | 0.0647 | 0.0947 | 0.93 | 1.56 | 0.000 | 122 / 110 |
| S | 0.800 | 3.45 | 0.0352 | 0.0446 | 0.94 | 2.28 | 0.035 | 127 / 115 |
| V | 0.990 | 4.00 | 0.0461 | 0.0482 | 1.09 | 1.55 | 0.000 | 130 / 117 |
| F | 0.870 | 1.46 | 0.0570 | 0.0617 | 1.13 | 2.79 | 0.000 | 92 / 76 |
| Q | 0.995 | 1.14 | 0.0398 | 0.0168 | 1.09 | 1.78 | 0.000 | 125 / 118 |
| *réel train vs test (référence)* | 0.885 | 0.19 | 0.0051 | 0.0039 | 1.00 | – | – | – |

## Expérience 1 — échelle de guidage w

| w | Cohérence ↑ | Fréchet ↓ | Diversité / réel | Quasi-copies | ms / battement |
|---|---|---|---|---|---|
| 0 | 0.701 | 3.37 | 1.08 | 0.000 | 105.9 |
| 0.5 | 0.853 | 1.10 | 1.06 | 0.002 | 222.9 |
| 1 | 0.911 | 2.01 | 1.05 | 0.007 | 206.1 |
| 2 | 0.980 | 5.55 | 1.03 | 0.016 | 213.8 |
| 4 | 0.993 | 10.08 | 1.00 | 0.010 | 194.4 |

## Expérience 2 — nombre de pas d'échantillonnage

| Méthode | Pas | Cohérence ↑ | Fréchet ↓ | ms / battement |
|---|---|---|---|---|
| DDIM | 10 | 0.902 | 1.94 | 19.1 |
| DDIM | 20 | 0.926 | 2.28 | 39.4 |
| DDIM | 50 | 0.936 | 2.25 | 101.7 |
| DDIM | 100 | 0.930 | 2.12 | 195.4 |
| DDIM | 250 | 0.926 | 2.01 | 507.0 |
| DDPM | 1000 | 0.930 | 1.83 | 2389.5 |

## Utilité — classifieur testé sur le test réel

Augmentation : chaque classe complétée jusqu'à 2000 exemples ; TSTR : 1000 battements synthétiques par classe.

| Jeu d'entraînement | Macro-F1 | F1 N | F1 S | F1 V | F1 F | F1 Q |
|---|---|---|---|---|---|---|
| real | 0.897 ± 0.000 | 0.991 | 0.770 | 0.960 | 0.773 | 0.992 |
| real+oversampling | 0.907 ± 0.000 | 0.992 | 0.789 | 0.960 | 0.802 | 0.993 |
| real+synthetic | 0.903 ± 0.000 | 0.991 | 0.778 | 0.963 | 0.791 | 0.993 |
| synthetic_only (TSTR) | 0.599 ± 0.000 | 0.894 | 0.344 | 0.646 | 0.197 | 0.915 |

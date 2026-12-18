# Résultats d'évaluation (générés automatiquement par `src/evaluate.py`)

Checkpoint : `runs/default/checkpoints/ema.pt` (époque 40)

Classifieur de référence (réel → test réel) : macro-F1 = 0.914

## Réglage principal — métriques par classe

Réglage : {'method': 'ddim', 'steps': 100, 'guidance': 1.0}, 68.5 ms / battement

| Classe | Cohérence ↑ | Fréchet ↓ | RMSE moyenne ↓ | RMSE ACF ↓ | Diversité / réel | DCR / réel | Quasi-copies | Longueur synth. / réelle |
|---|---|---|---|---|---|---|---|---|
| N | 0.996 | 0.19 | 0.0223 | 0.0333 | 0.96 | 1.22 | 0.002 | 111 / 110 |
| S | 0.962 | 5.92 | 0.0332 | 0.0150 | 0.95 | 0.82 | 0.096 | 117 / 115 |
| V | 1.000 | 3.51 | 0.0604 | 0.0230 | 1.10 | 1.29 | 0.006 | 126 / 117 |
| F | 0.968 | 5.63 | 0.0277 | 0.0483 | 0.93 | 0.96 | 0.050 | 76 / 76 |
| Q | 1.000 | 2.02 | 0.0809 | 0.0412 | 0.88 | 1.06 | 0.034 | 122 / 118 |
| *réel train vs test (référence)* | 0.947 | 0.33 | 0.0051 | 0.0033 | 1.00 | – | – | – |

## Expérience 1 — échelle de guidage w

| w | Cohérence ↑ | Fréchet ↓ | Diversité / réel | Quasi-copies | ms / battement |
|---|---|---|---|---|---|
| 0 | 0.874 | 0.30 | 1.03 | 0.011 | 34.8 |
| 0.5 | 0.963 | 1.50 | 0.99 | 0.021 | 68.6 |
| 1 | 0.983 | 3.42 | 0.97 | 0.028 | 68.8 |
| 2 | 0.998 | 6.19 | 0.93 | 0.042 | 68.5 |
| 4 | 0.998 | 8.59 | 0.87 | 0.040 | 68.7 |

## Expérience 2 — nombre de pas d'échantillonnage

| Méthode | Pas | Cohérence ↑ | Fréchet ↓ | ms / battement |
|---|---|---|---|---|
| DDIM | 10 | 0.987 | 4.51 | 6.9 |
| DDIM | 20 | 0.989 | 4.65 | 13.9 |
| DDIM | 50 | 0.987 | 4.33 | 34.3 |
| DDIM | 100 | 0.983 | 3.92 | 68.8 |
| DDIM | 250 | 0.983 | 3.65 | 172.5 |
| DDPM | 1000 | 0.989 | 3.35 | 689.5 |

## Utilité — classifieur testé sur le test réel

Augmentation : chaque classe complétée jusqu'à 6000 exemples ; TSTR : 3000 battements synthétiques par classe.

| Jeu d'entraînement | Macro-F1 | F1 N | F1 S | F1 V | F1 F | F1 Q |
|---|---|---|---|---|---|---|
| real | 0.918 ± 0.001 | 0.993 | 0.833 | 0.967 | 0.804 | 0.993 |
| real+oversampling | 0.928 ± 0.004 | 0.993 | 0.857 | 0.967 | 0.829 | 0.992 |
| real+synthetic | 0.923 ± 0.002 | 0.993 | 0.844 | 0.967 | 0.815 | 0.993 |
| synthetic_only (TSTR) | 0.801 ± 0.005 | 0.971 | 0.535 | 0.887 | 0.656 | 0.956 |

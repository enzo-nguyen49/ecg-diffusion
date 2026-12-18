# 🫀 ECG synthétiques par diffusion

**Générer des battements cardiaques réalistes pour rééquilibrer un jeu de données médical, sans recopier les patients.**

Projet final du module *Generative AI*, ESEO 2026-2027 (enseignant : K. Kadri)

| | |
|---|---|
| **Auteurs** | **Enzo NGUYEN**, **Noah GOGEON** (binôme) |
| **Famille de modèle** | Modèle de diffusion : DDPM conditionnel 1D avec guidage *classifier-free* |
| **Dataset Kaggle** | [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (MIT-BIH) |
| **Application** | Notebook Kaggle/Colab, scripts en ligne de commande et interface Gradio |

> ⚠️ Les signaux produits sont **synthétiques**. Ils servent à un usage pédagogique et de recherche, et n'ont **aucune valeur diagnostique**.

---

## Sommaire
1. [Problématique](#1-problématique)
2. [Données](#2-données)
3. [Modèle](#3-modèle)
4. [Installation et exécution](#4-installation-et-exécution)
5. [Évaluation : méthode](#5-évaluation--méthode)
6. [Résultats](#6-résultats)
7. [Analyse critique, limites et pistes](#7-analyse-critique-limites-et-pistes)
8. [Structure du dépôt](#8-structure-du-dépôt)
9. [Sources, outils d'IA et contributions](#9-sources-outils-dia-et-contributions)

---

## 1. Problématique

Les détecteurs automatiques d'arythmies sont entraînés sur des électrocardiogrammes (ECG) annotés par des cardiologues. Ces données posent trois problèmes :

* **Rareté.** Chaque annotation coûte cher, car elle mobilise un cardiologue.
* **Confidentialité.** Ce sont des données de santé, encadrées par le RGPD : on ne peut pas les partager librement.
* **Déséquilibre.** Les battements anormaux, qui sont justement ceux qu'il faut détecter, sont très minoritaires. Dans notre dataset, la classe « fusion » (F) représente moins de **1 %** des battements.

**Question du projet.** Un modèle génératif peut-il produire des battements cardiaques **plausibles**, **variés** et **nouveaux** (pas des copies de patients), pour une classe d'arythmie choisie ? Ces battements sont-ils **utiles** pour entraîner un détecteur ?

| | |
|---|---|
| **Ce qui est généré** | Un battement de 187 points (1,5 s à 125 Hz), d'une classe AAMI choisie : N, S, V, F ou Q |
| **Entrées** | Un bruit gaussien, la classe voulue, l'échelle de guidage *w* et le nombre de pas |
| **Sorties** | Des signaux au format du dataset (`.npz` / `.csv`), des figures, et le débruitage pas à pas |
| **Usage visé** | Augmenter les classes rares, partager des données sans exposer de patients, enseigner la diffusion |

**Pourquoi un modèle de diffusion ?**

* **Face au GAN.** L'entraînement repose sur une simple régression du bruit (MSE) : il est stable et sans jeu adversarial. Il n'y a pas d'effondrement de modes, ce qui compte quand la diversité fait partie de l'objectif.
* **Face au VAE.** Les échantillons sont plus nets, car la perte n'est pas une simple reconstruction moyennée.
* **Le conditionnement par classe est naturel.** Le guidage *classifier-free* permet en plus de régler finement le compromis fidélité/diversité.
* **C'est la suite directe du cours.** On passe des images de sprites à une série temporelle.

## 2. Données

| | |
|---|---|
| **Lien** | <https://www.kaggle.com/datasets/shayanfazeli/heartbeat> (fichiers `mitbih_train.csv` et `mitbih_test.csv`) |
| **Origine** | La [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) de PhysioNet : 48 enregistrements de 30 min, 47 patients. Le prétraitement est celui de Kachuee et al. (2018) |
| **Licence** | La base d'origine est sous **Open Data Commons Attribution v1.0** (PhysioNet). La page Kaggle indique une licence **« Unknown »** (non précisée). Comme le dataset est un dérivé prétraité de MIT-BIH, nous appliquons les conditions de la base d'origine : citation des sources (§9), aucune redistribution. Les données ne sont **pas** redistribuées dans ce dépôt : `scripts/download_data.sh` les télécharge |
| **Taille** | 87 554 battements d'entraînement et 21 892 de test, sur 187 points, en 5 classes. Après extraction de la validation : 78 799 en train, 8 755 en validation, 21 892 en test |
| **Classes (AAMI)** | N normal, S supraventriculaire, V ventriculaire, F fusion, Q inclassable ou stimulé |

Pour afficher la répartition, les exemples et les longueurs, lancez `python -m src.eda` : les figures vont dans `results/eda/`.

| Séparation | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|
| train | 65 224 (82,8 %) | 2 001 (2,5 %) | 5 209 (6,6 %) | **577 (0,7 %)** | 5 788 (7,3 %) | 78 799 |
| validation | 7 247 | 222 | 579 | 64 | 643 | 8 755 |
| test | 18 118 | 556 | 1 448 | 162 | 1 608 | 21 892 |

Le train ne contient aucun doublon exact, et toutes les amplitudes sont dans [0, 1].

![répartition des classes](results/eda/class_distribution.png)

**Transformations, dans l'ordre :**

1. **Séparation train/test.** On garde celle fournie. Le **test n'est jamais vu** par le modèle génératif, et il ne sert à régler aucun hyperparamètre.
2. **Validation.** 10 % du train sont extraits, de façon **stratifiée par classe** (graine 42), avant toute autre opération. Ils servent à suivre la perte.
3. **Remplissage.** Les signaux passent de 187 à 192 points en ajoutant des zéros, comme le remplissage d'origine. Il faut une longueur divisible par 4 pour les deux sous-échantillonnages du U-Net.
4. **Changement d'échelle.** Les amplitudes passent de [0, 1] à [-1, 1], l'échelle utilisée par Ho et al. pour les images. Il n'y a pas de normalisation apprise sur les données, donc aucun risque de fuite.
5. **Rééquilibrage du tirage.** Pendant l'entraînement uniquement, les classes sont tirées avec un poids ∝ 1/√effectif (`sampler: sqrt`), pour que les classes rares soient vues plus souvent. L'ablation `configs/natural_sampling.yaml` mesure l'effet de ce choix.

## 3. Modèle

### 3.1 Principe (Ho et al., 2020)

* **Processus direct fixe.** Le battement est détruit progressivement par du bruit gaussien :
  `x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε`, avec `ε ~ N(0, I)` et `ᾱ_t = ∏(1−β_s)`. Le calendrier `β_t` est linéaire, de 1e-4 à 0,02, avec **T = 1000**.
* **Processus inverse appris.** Un réseau `ε_θ(x_t, t, y)` prédit le bruit. On minimise `L_simple = E ‖ε − ε_θ(x_t, t, y)‖²`.
![processus direct sur un vrai battement V](results/figures/forward_noising.png)

* **Génération.** On part de `x_T ~ N(0, I)` et on applique 1000 pas d'**échantillonnage ancestral DDPM**, l'algorithme 2 du papier, avec `σ_t² = β_t` et `x̂_0` borné dans [-1, 1]. On peut aussi utiliser **DDIM** (Song et al., 2021) : c'est le même réseau sans réentraînement, sur 10 à 250 pas, de façon déterministe.
* **Guidage *classifier-free*** (Ho & Salimans, 2022). Pendant l'entraînement, la classe est remplacée par un token « vide » avec une probabilité de 10 %. À la génération, on combine :
  `ε̃ = (1+w)·ε_θ(x_t,t,y) − w·ε_θ(x_t,t,∅)`.
  Avec `w = 0`, on a un conditionnement simple. Avec `w > 0`, la classe est plus marquée mais la diversité diminue.

### 3.2 Architecture : un U-Net 1D (`src/model.py`)

```
x_t (1×192) ─ Conv ─┬─ [ResBlock×2] 64  ──────────────────────────────┐ (skip)
                    ├─ ↓2 [ResBlock×2] 128 ─────────────────────┐     │
                    └─ ↓2 [ResBlock×2] 256 ─┐                   │     │
                         Milieu : ResBlock → Self-attention → ResBlock
                    ┌─ [ResBlock×2] 256 ←───┘ concat ↑2 ─────────┘     │
                    ├─ [ResBlock×2] 128 ←──────────── concat ↑2 ───────┘
                    └─ [ResBlock×2] 64  → GroupNorm → SiLU → Conv → ε̂ (1×192)
Embeddings : t → sinusoïdes → MLP ;  y → Embedding(5 + 1 « vide ») ;  la somme module chaque ResBlock (scale/shift)
```

Chaque **bloc résiduel** enchaîne GroupNorm, SiLU, une convolution k=3 et une modulation `h·(1+scale)+shift`. La **self-attention** (4 têtes) travaille à la résolution 48 : elle relie des parties éloignées du battement, comme le QRS et l'onde T. Le modèle complet compte environ 5,2 M de paramètres (valeur exacte dans `runs/default/config.yaml`).

### 3.3 Hyperparamètres (`configs/default.yaml`)

| Paramètre | Valeur | Justification |
|---|---|---|
| T, β | 1000, linéaire 1e-4 → 0,02 | Les valeurs de Ho et al. |
| Optimiseur | AdamW, lr 2e-4, warmup 500 pas, gradient borné à 1 | Les réglages DDPM usuels |
| Lot, époques | 256, 40 (≈ 12 000 pas) | Environ 25 min sur un GPU T4 ou P100 |
| EMA des poids | 0,999 | Des échantillons plus propres que les poids bruts |
| p_uncond | 0,1 | Le choix de Ho & Salimans |
| Tirage des classes | 1/√effectif | Les classes rares sont vues plus souvent |
| Graine | 42 (données et entraînement), plus des graines fixes par expérience | Reproductibilité |

## 4. Installation et exécution

### Option A : Kaggle, recommandée (GPU gratuit)
1. Créez un nouveau notebook Kaggle et importez `notebooks/ecg_diffusion_kaggle.ipynb` (*File → Import notebook*).
2. Réglez *Settings* : *Accelerator* sur **GPU**, *Internet* sur **On**. Puis faites *Add Input*, recherchez **heartbeat** et choisissez celui de *shayanfazeli*.
3. Mettez l'URL de ce dépôt dans `REPO_URL`, puis faites **Run All**.

Le notebook enchaîne exploration, entraînement, génération, évaluation et démo Gradio. Il produit aussi une archive `ecg_diffusion_outputs.zip` à remettre dans le dépôt.

### Option B : en local
```bash
git clone https://github.com/enzo-nguyen49/ecg-diffusion.git && cd ecg-diffusion
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/download_data.sh                           # nécessite ~/.kaggle/kaggle.json
bash scripts/run_all.sh configs/default.yaml data/heartbeat   # GPU ; sinon configs/cpu_small.yaml
```

### Commandes séparées
```bash
python -m src.eda      --data_dir data/heartbeat                                   # exploration
python -m src.train    --config configs/default.yaml --data_dir data/heartbeat     # entraînement (--resume pour reprendre)
python -m src.sample   --ckpt runs/default/checkpoints/ema.pt --classes F V --n 16 --guidance 1 --steps 100
python -m src.evaluate --config configs/default.yaml --data_dir data/heartbeat     # métriques et figures (--skip utility pour aller vite)
python app/app.py      --ckpt runs/default/checkpoints/ema.pt                      # interface : http://127.0.0.1:7860
```

**Sans GPU.** `configs/cpu_small.yaml` prend un sous-ensemble justifié (au plus 2000 battements par classe, F gardé en entier) et un U-Net plus petit. Comptez environ 30 à 60 min sur CPU.

**Test sans Kaggle.** `python -m src.data --make-fake data_fake && python -m src.train --config configs/smoke.yaml` lance tout le pipeline en quelques minutes sur des **données factices**. Cela sert uniquement à vérifier le code.

**Poids.** Les poids EMA sont versionnés pour les deux modèles : `runs/default/checkpoints/ema.pt` (modèle complet entraîné sur GPU, 21 Mo) et `runs/cpu_small/checkpoints/ema.pt` (modèle léger, 5 Mo). On peut donc générer des battements et lancer l'application **sans réentraîner**. `app/app.py` utilise le modèle complet par défaut.

## 5. Évaluation : méthode

Le guide le rappelle : *la qualité visuelle seule ne prouve pas la nouveauté*. On mesure donc **plausibilité, diversité, nouveauté et utilité**, toujours face au **test réel**. Les échantillons montrés ne sont **pas sélectionnés** : ce sont les premiers générés pour chaque classe, avec une graine fixe.

| Mesure | Ce qu'elle vérifie | Limite |
|---|---|---|
| **Cohérence de classe** | La part des battements générés pour la classe *c* qu'un CNN entraîné sur du réel classe bien en *c* | Ce n'est jamais mieux que le classifieur lui-même, qui se trompe aussi sur les classes rares |
| **Distance de Fréchet** | L'écart entre les distributions réelle et synthétique, mesuré dans l'espace des caractéristiques du CNN (le principe de la FID) | Elle dépend du CNN choisi et est biaisée pour les petits effectifs (F : environ 160 battements en test) |
| **RMSE moyenne, écart-type et autocorrélation** | La forme typique, la variabilité et la structure temporelle, par classe | Ces statistiques sont du 1er et du 2nd ordre seulement |
| **Diversité / réel** | La distance moyenne entre deux battements générés, divisée par la même distance entre deux réels. L'idéal est 1 : un résultat ≪ 1 indique un effondrement des modes | Du bruit gonfle artificiellement la diversité |
| **DCR et quasi-copies** | La distance de chaque battement généré à son **plus proche voisin du train**, comparée à celle d'un vrai battement du test. Une quasi-copie est un battement synthétique plus proche du train que 95 % des vrais battements du test | La distance L2 est sensible aux petits décalages temporels, et le test contient les mêmes patients que le train (voir §7) |
| **Utilité : TSTR et augmentation** | On compare quatre CNN identiques, entraînés sur (a) le réel, (b) le réel avec sur-échantillonnage naïf, (c) le réel plus du synthétique, (d) le **synthétique seul**. Tous sont testés sur le **test réel** (macro-F1, F1 par classe, 3 graines) | Le CNN est petit et non optimisé : c'est le gain *relatif* qui compte |

**Deux réglages comparés**, comme le demande le guide :

1. **L'échelle de guidage** *w* ∈ {0 ; 0,5 ; 1 ; 2 ; 4} : on observe le compromis fidélité/diversité.
2. **Le nombre de pas** : DDIM 10, 20, 50, 100 et 250, puis DDPM 1000. On observe le compromis qualité/temps.

En option, une **ablation d'entraînement** compare le tirage rééquilibré au tirage naturel (`configs/natural_sampling.yaml`).

## 6. Résultats

Deux niveaux de résultats sont prévus :

* **6.A Résultats préliminaires**, déjà dans le dépôt. Il s'agit de la version légère `configs/cpu_small.yaml`, entraînée sur CPU (2 cœurs, 56 min, 60 époques, environ 4 000 pas) : un U-Net de 1,3 M de paramètres, avec au plus 2 000 battements par classe. Les poids sont dans `runs/cpu_small/`, les métriques et figures dans `results/cpu_small/`.
* **6.B Résultats finaux.** C'est la configuration complète `configs/default.yaml`, entraînée sur Kaggle (GPU Tesla T4, 27,6 min, 40 époques, environ 12 000 pas) : U-Net de 5,2 M de paramètres, tout le train, évaluation complète avec 3 graines pour l'utilité (70 min). Les poids sont dans `runs/default/`, les métriques et figures dans `results/`. **Ce sont les résultats de référence du projet.**

### 6.A Résultats préliminaires (version légère, CPU)

#### Entraînement
![courbes de perte](runs/cpu_small/loss.png)

La perte d'entraînement `L_simple` chute de 0,96 à 0,04 en 5 époques, puis décroît lentement jusqu'à 0,023 à l'époque 60. La perte de validation est calculée avec les poids EMA et des bruits fixés. Elle est en retard au début, puisque l'EMA moyenne les poids passés, puis rejoint la perte d'entraînement : 0,023 contre 0,023 à la fin. Il n'y a **aucun signe de sur-apprentissage**. Les aperçus de `runs/cpu_small/previews/` sont crédibles dès l'époque 30.

#### Échantillons (non sélectionnés) et débruitage
| Réels (test) | Synthétiques (les 8 premiers générés de chaque classe) |
|---|---|
| ![](results/cpu_small/figures/real_grid.png) | ![](results/cpu_small/figures/synthetic_grid.png) |

![débruitage d'un battement F](results/cpu_small/figures/denoising_F.png)

Les morphologies propres à chaque classe sont reproduites :
* **V** : un complexe large et une repolarisation inversée ;
* **Q** : des formes de rythme stimulé ;
* **F** : une forme intermédiaire ;
* **S** : un battement prématuré à QRS fin.

Le débruitage montre que la silhouette n'apparaît qu'en fin de trajectoire (t < 200), conformément à la courbe de ᾱ_t du calendrier linéaire.

**Défauts visibles :**
* Quelques battements ratés (le 3ᵉ N est bruité et déformé).
* Un léger bruit résiduel dans la zone de remplissage, censée être exactement nulle.

![formes moyennes](results/cpu_small/figures/mean_std.png)
![autocorrélations](results/cpu_small/figures/autocorrelation.png)

#### Métriques par classe (DDIM 100 pas, *w* = 1, 200 battements par classe)

| Classe | Cohérence ↑ | Fréchet ↓ | RMSE moyenne ↓ | RMSE ACF ↓ | Diversité / réel | DCR / réel | Quasi-copies | Longueur synth. / réelle |
|---|---|---|---|---|---|---|---|---|
| N | 0.990 | 1.38 | 0.0647 | 0.0947 | 0.93 | 1.56 | 0.000 | 122 / 110 |
| S | 0.800 | 3.45 | 0.0352 | 0.0446 | 0.94 | 2.28 | 0.035 | 127 / 115 |
| V | 0.990 | 4.00 | 0.0461 | 0.0482 | 1.09 | 1.55 | 0.000 | 130 / 117 |
| F | 0.870 | 1.46 | 0.0570 | 0.0617 | 1.13 | 2.79 | 0.000 | 92 / 76 |
| Q | 0.995 | 1.14 | 0.0398 | 0.0168 | 1.09 | 1.78 | 0.000 | 125 / 118 |
| *réel train vs test (référence)* | 0.885 | 0.19 | 0.0051 | 0.0039 | 1.00 | – | – | – |

*Colonnes :* cohérence = part reconnue dans la bonne classe ; DCR / réel = distance médiane au plus proche voisin du train, rapportée à celle d'un vrai battement du test (> 1 : plus loin du train que le test) ; quasi-copies = part des synthétiques plus proches du train que 95 % des vrais battements du test ; longueur = points utiles avant le remplissage.

*Lecture :*
* **Cohérence.** La cohérence de classe des synthétiques (0,93 en moyenne) dépasse celle des **vrais** battements (0,885). Avec *w* = 1, le guidage produit des battements **plus typiques** que la réalité. C'est surtout visible pour S, que le classifieur confond souvent avec N.
* **Écart au réel.** La distance de Fréchet (de 1,1 à 4,0 selon la classe) reste nettement au-dessus de la référence réel/réel (0,19 en moyenne). La forme moyenne la moins bien reproduite est celle de N (RMSE 0,065, voir la figure ci-dessus) : la variante légère n'a vu que 2 000 des 65 000 battements N, alors que cette classe est la plus variée. V a la distance de Fréchet la plus élevée (4,0).

#### Nouveauté : le modèle recopie-t-il le train ?
![plus proches voisins](results/cpu_small/figures/nearest_neighbours.png)
![histogramme des DCR](results/cpu_small/figures/dcr_histogram.png)

**Les battements synthétiques sont en médiane 1,5 à 2,8 fois plus loin de leur plus proche voisin du train que ne l'est un vrai battement du test.** On compte **0 % de quasi-copies** pour N, V, F et Q.

**La seule exception est S (3,5 %).** Ce dataset contient de longues séries de battements S presque identiques, issues d'un même patient, et le modèle en reproduit quelques-uns. Il faut pondérer ce constat : comme le test partage ses patients avec le train (§7), la référence « test → train » est très proche du train. Être plus loin qu'elle ne prouve donc pas, à soi seul, la confidentialité.

#### Expérience 1 : guidage *w*
![compromis guidage](results/cpu_small/figures/exp_guidance.png)

| w | Cohérence ↑ | Fréchet ↓ | Diversité / réel | Quasi-copies | ms / battement |
|---|---|---|---|---|---|
| 0 | 0.701 | 3.37 | 1.08 | 0.000 | 105.9 |
| 0.5 | 0.853 | 1.10 | 1.06 | 0.002 | 222.9 |
| 1 | 0.911 | 2.01 | 1.05 | 0.007 | 206.1 |
| 2 | 0.980 | 5.55 | 1.03 | 0.016 | 213.8 |
| 4 | 0.993 | 10.08 | 1.00 | 0.010 | 194.4 |

*(DDIM 100 pas, 200 battements par classe. Avec w = 0, le temps est divisé par deux : une seule passe du réseau au lieu de deux.)*

C'est le compromis décrit par Ho & Salimans (2022) :
* **La cohérence de classe** monte de 0,70 (*w* = 0) à 0,99 (*w* = 4).
* **La diversité** baisse.
* **La distance de Fréchet** est minimale pour *w* = 0,5, puis remonte fortement : au-delà, les battements deviennent des « caricatures » de leur classe.

On peut donc choisir *w* selon l'usage : environ 0,5 pour le réalisme, 1 à 2 pour des classes sans ambiguïté.

#### Expérience 2 : nombre de pas d'échantillonnage
![compromis pas](results/cpu_small/figures/exp_steps.png)

| Méthode | Pas | Cohérence ↑ | Fréchet ↓ | ms / battement |
|---|---|---|---|---|
| DDIM | 10 | 0.902 | 1.94 | 19.1 |
| DDIM | 20 | 0.926 | 2.28 | 39.4 |
| DDIM | 50 | 0.936 | 2.25 | 101.7 |
| DDIM | 100 | 0.930 | 2.12 | 195.4 |
| DDIM | 250 | 0.926 | 2.01 | 507.0 |
| DDPM | 1000 | 0.930 | 1.83 | 2389.5 |

*(w = 1, 100 battements par classe, temps mesurés sur CPU.)*

* **DDIM réutilise le même réseau, sans réentraînement.** Avec seulement 10 pas, il obtient une qualité proche de celle du DDPM complet, **125 fois plus vite** (19 ms contre 2,4 s par battement sur CPU).
* **Le DDPM à 1000 pas reste le meilleur** : distance de Fréchet la plus faible et diversité égale au réel (0,99). Son bruit injecté à chaque pas corrige les erreurs du réseau.
* **Une observation pendant le développement** : sur un modèle encore insuffisamment entraîné, DDIM (déterministe) produisait du bruit alors que le DDPM donnait déjà des formes correctes. DDIM est donc plus sensible à la qualité de ε_θ.

#### Utilité pour la détection d'arythmies (CNN 1D, test réel, 1 graine)

| Jeu d'entraînement | Macro-F1 | F1 N | F1 S | F1 V | F1 F | F1 Q |
|---|---|---|---|---|---|---|
| réel seul | 0.897 | 0.991 | 0.770 | 0.960 | 0.773 | 0.992 |
| réel + sur-échantillonnage naïf | 0.907 | 0.992 | 0.789 | 0.960 | 0.802 | 0.993 |
| réel + synthétique | 0.903 | 0.991 | 0.778 | 0.963 | 0.791 | 0.993 |
| synthétique seul (TSTR) | 0.599 | 0.894 | 0.344 | 0.646 | 0.197 | 0.915 |

Dans la version légère, seule la classe F est complétée : elle passe de 577 à 2 000 exemples. S en a déjà 2 001.

* **L'augmentation par diffusion améliore légèrement la classe F** : son F1 passe de 0,773 à 0,791, et le macro-F1 de 0,897 à 0,903. **Mais elle ne fait pas mieux que la simple duplication de battements réels** (0,802 et 0,907). Les écarts sont du même ordre que la variation due au hasard de l'entraînement : le F1 de S bouge de ±0,02 alors que S n'a pas été modifiée. Avec une seule graine, **on ne peut pas conclure à un gain**. La version GPU utilise 3 graines pour trancher.
* **Un classifieur entraîné uniquement sur du synthétique (TSTR) atteint un macro-F1 de 0,60** sur le vrai test. Les synthétiques portent donc une bonne partie de l'information de classe (N 0,89, Q 0,92), mais pas assez pour les frontières fines entre classes rares (F 0,20, S 0,34). L'entraînement équilibré (1 000 par classe), face à un test très déséquilibré, pénalise aussi la précision sur les classes rares.
* **Conclusion honnête à ce stade** : les battements sont réalistes et nouveaux, mais leur intérêt pour la classification reste à démontrer sur le modèle complet.

### 6.B Résultats finaux (GPU Kaggle, configuration complète)

Notebook exécuté : *ECG synthetiques par diffusion (DDPM) - ESEO Gen AI* (Kaggle, version 1, « Save & Run All », 99 min au total). Configuration : `runs/default/config.yaml`.

| | |
|---|---|
| Matériel | GPU Tesla T4 (15,6 Go), PyTorch 2.11, Python 3.13 |
| Modèle | U-Net 1D, 5 239 105 paramètres |
| Entraînement | 40 époques (environ 12 300 pas), **27,6 min** |
| Perte finale | train 0,0185, **validation 0,0178** |

#### Entraînement
![courbes de perte](runs/default/loss.png)

La perte chute dès la 2ᵉ époque (0,48 → 0,031), puis diminue régulièrement jusqu'à 0,0178 en validation. La perte de validation (poids EMA, sans dropout) reste **sous** la perte d'entraînement : il n'y a **aucun sur-apprentissage** de la perte. Le modèle complet atteint dès l'époque 8 la perte finale de la version légère (0,023).

#### Échantillons (non sélectionnés) et débruitage
| Réels (test) | Synthétiques (les 8 premiers générés de chaque classe, DDIM 100 pas, *w* = 1) |
|---|---|
| ![](results/figures/real_grid.png) | ![](results/figures/synthetic_grid.png) |

![processus inverse, classe V](results/figures/denoising_V.png)
![formes moyennes](results/figures/mean_std.png)
![autocorrélations](results/figures/autocorrelation.png)

**Par rapport à la version légère :**
* Les battements N sont bien plus variés et réalistes.
* La longueur utile est désormais correcte : 111 points contre 110 pour N, et 76 contre 76 pour F.
* Le bruit résiduel de la zone de remplissage a quasiment disparu.

**Défauts visibles :**
* Un battement S (le 3ᵉ) n'a pas de fin nette : il n'y a pas de remplissage par des zéros.
* **Plusieurs battements F se ressemblent beaucoup** (les 1ᵉʳ, 2ᵉ, 5ᵉ, 7ᵉ et 8ᵉ). C'est un premier signe de **concentration sur quelques modes** pour la classe la plus rare, confirmé par les mesures ci-dessous.

#### Métriques par classe (DDIM 100 pas, *w* = 1, 500 battements par classe)

| Classe | Cohérence ↑ | Fréchet ↓ | RMSE moyenne ↓ | RMSE ACF ↓ | Diversité / réel | DCR / réel | Quasi-copies | Longueur synth. / réelle |
|---|---|---|---|---|---|---|---|---|
| N | 0.996 | 0.19 | 0.0223 | 0.0333 | 0.96 | 1.22 | 0.002 | 111 / 110 |
| S | 0.962 | 5.92 | 0.0332 | 0.0150 | 0.95 | 0.82 | 0.096 | 117 / 115 |
| V | 1.000 | 3.51 | 0.0604 | 0.0230 | 1.10 | 1.29 | 0.006 | 126 / 117 |
| F | 0.968 | 5.63 | 0.0277 | 0.0483 | 0.93 | 0.96 | 0.050 | 76 / 76 |
| Q | 1.000 | 2.02 | 0.0809 | 0.0412 | 0.88 | 1.06 | 0.034 | 122 / 118 |
| *réel train vs test (référence)* | 0.947 | 0.33 | 0.0051 | 0.0033 | 1.00 | – | – | – |

*Lecture :*
* **La classe N est presque parfaite.** Sa distance de Fréchet (0,19) est même inférieure à la référence réel/réel moyenne (0,33).
* **Les classes rares sont nettement moins bien modélisées** : 5,9 pour S et 5,6 pour F.
* **La cohérence de classe est très élevée** : de 0,96 à 1,00, contre 0,947 pour de vrais battements. Avec *w* = 1, les battements générés sont plus « typiques » que la réalité.

#### Nouveauté : le modèle recopie-t-il le train ?
![plus proches voisins](results/figures/nearest_neighbours.png)
![histogramme des DCR](results/figures/dcr_histogram.png)

* **N et V ne posent pas de problème.** Leurs battements synthétiques sont **plus loin** du train qu'un vrai battement du test (DCR / réel = 1,22 et 1,29), avec 0,2 % et 0,6 % de quasi-copies.
* **S et F montrent une mémorisation partielle.**
  * Pour S, la DCR est de 0,82 fois celle du test et **9,6 %** des battements sont des quasi-copies.
  * Pour F, ces chiffres sont de 0,96 et **5 %**. La figure le montre : les deux battements F sont superposés à un battement du train (d = 0,21 et 0,25).
* **L'explication la plus probable** : ces classes n'ont que 2 001 et 577 exemples, et le tirage rééquilibré (`sampler: sqrt`) les montre au réseau beaucoup plus souvent. Il les « apprend par cœur ». Le guidage *w* = 1 accentue ce phénomène (voir l'expérience 1).

C'est **la limite principale du modèle** pour un usage de partage de données.

#### Expérience 1 : guidage *w*
![compromis guidage](results/figures/exp_guidance.png)

| w | Cohérence ↑ | Fréchet ↓ | Diversité / réel | Quasi-copies | ms / battement |
|---|---|---|---|---|---|
| 0 | 0.874 | 0.30 | 1.03 | 0.011 | 34.8 |
| 0.5 | 0.963 | 1.50 | 0.99 | 0.021 | 68.6 |
| 1 | 0.983 | 3.42 | 0.97 | 0.028 | 68.8 |
| 2 | 0.998 | 6.19 | 0.93 | 0.042 | 68.5 |
| 4 | 0.998 | 8.59 | 0.87 | 0.040 | 68.7 |

On retrouve le compromis de Ho & Salimans (2022), plus net encore que sur CPU :
* **Sans guidage** (*w* = 0), la distance de Fréchet vaut **0,30**, c'est-à-dire **au niveau de la référence réel/réel (0,33)**. La diversité est égale à celle du réel (1,03) et les quasi-copies tombent à 1,1 %. Le modèle reproduit alors fidèlement la distribution réelle.
* **Avec le guidage**, chaque classe devient quasi parfaitement reconnaissable (0,874 → 0,998). En contrepartie, la distribution s'éloigne du réel (Fréchet × 28 à *w* = 4), la diversité baisse (0,87) et la mémorisation augmente (4 %).

**Conclusion pratique** : *w* = 0 à 0,5 convient pour des données réalistes et partageables, *w* ≥ 1 pour des exemples « de manuel » très typiques. Le réglage principal (*w* = 1), choisi avant les résultats, n'est donc **pas** le plus réaliste.

#### Expérience 2 : nombre de pas d'échantillonnage
![compromis pas](results/figures/exp_steps.png)

| Méthode | Pas | Cohérence ↑ | Fréchet ↓ | ms / battement |
|---|---|---|---|---|
| DDIM | 10 | 0.987 | 4.51 | 6.9 |
| DDIM | 20 | 0.989 | 4.65 | 13.9 |
| DDIM | 50 | 0.987 | 4.33 | 34.3 |
| DDIM | 100 | 0.983 | 3.92 | 68.8 |
| DDIM | 250 | 0.983 | 3.65 | 172.5 |
| DDPM | 1000 | 0.989 | 3.35 | 689.5 |

*(*w* = 1, 300 battements par classe, temps mesurés sur GPU T4.)*

* **Plus on fait de pas, meilleure est la qualité.** La distance de Fréchet passe de 4,5 (DDIM 10 pas) à 3,35 (DDPM 1000 pas), et les quasi-copies de 6,3 % à 2,3 %.
* **Le temps de génération est proportionnel au nombre de pas** : 6,9 ms contre 690 ms par battement, soit un facteur 100.
* **DDIM 100 pas offre un compromis raisonnable** : il récupère environ la moitié de l'écart de qualité entre 10 et 1000 pas, pour 10 % du temps. DDIM 250 pas en récupère les trois quarts, pour 25 % du temps.
* **Comparaison avec la version CPU** : le modèle légèrement entraîné ne profitait presque pas des pas supplémentaires. Avec un réseau ε_θ mieux entraîné, chaque pas apporte davantage.

#### Utilité pour la détection d'arythmies (CNN 1D, test réel, **3 graines**)

| Jeu d'entraînement | Macro-F1 | F1 N | F1 S | F1 V | F1 F | F1 Q |
|---|---|---|---|---|---|---|
| réel seul | 0.918 ± 0.001 | 0.993 | 0.833 | 0.967 | 0.804 | 0.993 |
| réel + sur-échantillonnage naïf | 0.928 ± 0.004 | 0.993 | 0.857 | 0.967 | 0.829 | 0.992 |
| réel + synthétique | 0.923 ± 0.002 | 0.993 | 0.844 | 0.967 | 0.815 | 0.993 |
| synthétique seul (TSTR) | 0.801 ± 0.005 | 0.971 | 0.535 | 0.887 | 0.656 | 0.956 |

*(Chaque classe rare est complétée jusqu'à 6 000 exemples. TSTR : 3 000 battements synthétiques par classe.)*

* **Le TSTR progresse fortement : 0,801 contre 0,60 sur CPU.** Un détecteur entraîné **sans aucun battement réel** obtient 0,97 de F1 sur N, 0,96 sur Q et 0,89 sur V. Les synthétiques portent donc l'essentiel de l'information diagnostique, mais pas assez pour S (0,54) et F (0,66), justement les classes mal modélisées.
* **L'augmentation améliore légèrement le détecteur** : macro-F1 0,918 → 0,923 (+0,005, au-delà de l'écart-type de 0,001 à 0,002). Le gain porte sur les classes rares : S 0,833 → 0,844 et F 0,804 → 0,815.
* **Mais la simple duplication de vrais battements fait mieux** : 0,928. Une explication cohérente avec la section Nouveauté : pour S et F, une partie des synthétiques sont des quasi-copies du train, donc proches d'une duplication, mais un peu moins fidèles. Le générateur n'apporte pas assez de **diversité nouvelle** sur ces classes pour battre la duplication.

**Conclusion honnête** : le DDPM produit des battements réalistes et majoritairement nouveaux, surtout sans guidage. Il permet d'entraîner un détecteur correct sans données réelles (TSTR 0,80), ce qui est intéressant pour le partage de données. En revanche, dans cette configuration, il ne bat pas le sur-échantillonnage naïf pour l'augmentation. Les pistes pour y parvenir sont décrites en §7.

## 7. Analyse critique, limites et pistes

*Les points ci-dessous s'appuient surtout sur les résultats finaux (6.B), complétés par la comparaison avec la version légère (6.A).*

* **La fuite entre patients.** Dans le dataset Kaggle, la séparation train/test se fait **par battement et non par patient**, et aucun identifiant patient n'est fourni. Les mêmes 47 patients se retrouvent donc des deux côtés. Conséquences :
  * Les scores de classification sont **optimistes** pour un patient inconnu.
  * La référence de distance « test → train » est artificiellement faible.

  Pour des conclusions cliniques, il faudrait repartir de PhysioNet avec une séparation inter-patients (de Chazal et al., 2004).
* **La mémorisation des classes rares.** Dans la version complète, on observe 9,6 % de quasi-copies pour S et 5 % pour F, contre moins de 1 % pour N et V. Plusieurs battements F générés sont presque identiques entre eux. Trois facteurs se combinent :
  * il y a très peu d'exemples (2 001 et 577) ;
  * le tirage rééquilibré les répète souvent ;
  * le guidage *w* = 1 pousse vers les exemples les plus typiques.

  Les longues séries de battements S quasi identiques d'un même patient aggravent le phénomène. Un taux faible de quasi-copies n'est **pas** une garantie formelle de confidentialité : il faudrait par exemple un entraînement avec confidentialité différentielle (DP-SGD).
* **Le guidage améliore la lisibilité, pas le réalisme.** Sans guidage, la distance de Fréchet est au niveau réel/réel (0,30 contre 0,33). Avec *w* = 4, elle est 28 fois plus grande, et la mémorisation augmente. Il aurait fallu choisir *w* = 0 à 0,5 pour l'expérience d'utilité. C'est la première amélioration à tester.
* **Les métriques reposent sur un CNN.** Cohérence et distance de Fréchet dépendent du classifieur, qui se trompe lui-même sur S et F. Les distances de Fréchet sont biaisées pour les petits effectifs (F : 162 battements de test). Les distances aux plus proches voisins sont calculées sur au plus 1 500 battements de train par classe dans la version légère.
* **Les artefacts.** Dans la version légère, il reste un bruit résiduel d'environ 0,02 dans la zone de remplissage (la mesure de longueur utilise un seuil de 0,03), et les battements sont 7 à 16 points trop longs. La version complète corrige presque entièrement ces défauts : les longueurs sont à ±9 points près, exactes pour N et F. Il reste quelques battements sans fin nette (S).
* **Ce que les métriques ne disent pas.** Aucune métrique ne remplace l'avis d'un cardiologue. On génère un battement isolé, sans rythme cardiaque ni intervalle RR.

**Pistes d'amélioration :**

* Refaire l'expérience d'utilité avec *w* = 0 à 0,5, qui donne des battements plus variés et moins mémorisés.
* Lancer l'ablation `configs/natural_sampling.yaml`, pour mesurer l'effet du tirage rééquilibré sur la mémorisation de S et F.
* Filtrer les quasi-copies avant le partage ou l'augmentation : rejeter les battements dont la DCR est inférieure au 5ᵉ percentile.
* Séparation inter-patients.
* Calendrier de bruit en cosinus ou paramétrisation *v*.
* Conditionnement par l'intervalle RR.
* Génération multi-battements.
* Comparaison avec un WGAN-GP ou un VAE sur les mêmes métriques.
* Évaluation par un expert.
* Entraînement avec DP-SGD.

## 8. Structure du dépôt

```
├── README.md                  ce document
├── requirements.txt           dépendances
├── LICENSE                    MIT (code uniquement)
├── configs/
│   ├── default.yaml           configuration principale (GPU), graines comprises
│   ├── natural_sampling.yaml  ablation : sans rééquilibrage des classes
│   ├── cpu_small.yaml         variante légère pour PC sans GPU
│   └── smoke.yaml             test rapide sur données factices
├── src/
│   ├── data.py                chargement, séparations, prétraitement, données factices
│   ├── eda.py                 exploration du dataset
│   ├── model.py               U-Net 1D conditionnel
│   ├── diffusion.py           DDPM (direct, perte, échantillonnage), DDIM, guidage
│   ├── train.py               entraînement (EMA, AMP, courbes, aperçus, reprise)
│   ├── sample.py              génération en ligne de commande et trajectoire de débruitage
│   ├── classifier.py          CNN 1D d'évaluation
│   ├── metrics.py             autocorrélation, plus proches voisins, diversité, Fréchet
│   ├── evaluate.py            évaluation complète, deux expériences, utilité
│   ├── checkpoint.py, plots.py, utils.py
├── notebooks/ecg_diffusion_kaggle.ipynb   le POC de bout en bout (Kaggle / Colab)
├── app/app.py                 interface Gradio
├── scripts/                   download_data.sh, run_all.sh
├── runs/cpu_small/            modèle léger pré-entraîné : config.yaml, history.csv, loss.png, previews/, checkpoints/ema.pt
├── runs/default/              modèle complet (GPU Kaggle) : config.yaml, history.csv, loss.png, previews/, checkpoints/ema.pt
└── results/
    ├── eda/                   exploration du dataset
    ├── cpu_small/             métriques, summary.md, figures et échantillons du modèle léger
    ├── figures/, metrics.json, summary.md   modèle complet (résultats finaux, §6.B)
    └── samples/               exemples générés par src/sample.py
```

## 9. Sources, outils d'IA et contributions

### Références
* J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models*. NeurIPS 2020, arXiv:2006.11239.
* J. Ho, T. Salimans. *Classifier-Free Diffusion Guidance*. arXiv:2207.12598, 2022.
* J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models*. ICLR 2021.
* A. Nichol, P. Dhariwal. *Improved Denoising Diffusion Probabilistic Models*. ICML 2021.
* M. Kachuee, S. Fazeli, M. Sarrafzadeh. *ECG Heartbeat Classification: A Deep Transferable Representation*. IEEE ICHI 2018, arXiv:1805.00794 (le dataset Kaggle).
* G. Moody, R. Mark. *MIT-BIH Arrhythmia Database* (v1.0.0), PhysioNet, 2005, doi:10.13026/C2F305. Aussi : *The impact of the MIT-BIH Arrhythmia Database*, IEEE EMB 20(3), 2001.
* P. de Chazal et al. *Automatic classification of heartbeats using ECG morphology and heartbeat interval features*. IEEE TBME, 2004 (séparation inter-patients).
* Le cours *Generative AI* de K. Kadri (ESEO) : origines et mathématiques des modèles de diffusion, et l'exemple des sprites.

### Outils d'IA utilisés
*À rédiger honnêtement par le binôme, comme l'exige le guide.* Par exemple :

> Nous avons utilisé l'assistant **Claude (Anthropic)** pour discuter du choix du sujet, pour produire une première version de la structure du dépôt, du code (modèle, diffusion, évaluation, application, notebook) et de ce README. L'assistant a aussi exécuté le pré-entraînement léger sur CPU (§6.A). L'assistant a également piloté, à notre demande, la mise en place et le lancement du notebook sur notre compte Kaggle, puis a rédigé une première analyse des résultats (§6.B). Nous avons relu et testé ce code, vérifié les résultats et l'analyse. Les parties que nous avons modifiées ou écrites nous-mêmes sont : …

### Contributions du binôme
Le projet a été mené **entièrement en binôme, à deux sur le même poste** (programmation en binôme, *pair programming*). Toutes les étapes ont donc été réalisées ensemble par **Enzo NGUYEN** et **Noah GOGEON**, avec une part égale :

| Tâche | Réalisée par |
|---|---|
| Choix du sujet, recherche bibliographique | Enzo NGUYEN et Noah GOGEON, ensemble |
| Préparation et exploration des données | Enzo NGUYEN et Noah GOGEON, ensemble |
| Modèle et diffusion (compréhension, relecture, tests) | Enzo NGUYEN et Noah GOGEON, ensemble |
| Entraînement sur Kaggle, suivi | Enzo NGUYEN et Noah GOGEON, ensemble |
| Évaluation et expériences | Enzo NGUYEN et Noah GOGEON, ensemble |
| Application Gradio et notebook | Enzo NGUYEN et Noah GOGEON, ensemble |
| Analyse des résultats, README | Enzo NGUYEN et Noah GOGEON, ensemble |

Les commits sont faits depuis le compte GitHub d'Enzo, sur le poste partagé : leur auteur ne reflète pas la répartition du travail.

"""Évaluation complète du modèle génératif (figures + métriques + deux expériences de réglage + utilité).

    python -m src.evaluate --config configs/default.yaml --ckpt runs/default/checkpoints/ema.pt

Sorties (evaluation.out_dir, par défaut results/) :
    metrics.json              toutes les valeurs numériques
    summary.md                tableaux prêts à copier dans le README
    figures/*.png             grilles, formes moyennes, autocorrélations, voisins, débruitage, compromis...
    samples_main.npz          les battements synthétiques du réglage principal (non triés)

Les échantillons montrés ne sont PAS sélectionnés : on affiche les premiers générés de chaque classe.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_generator
from .classifier import classification_report, predict, train_classifier
from .data import CLASS_NAMES, NUM_CLASSES, class_counts, from_model_space, load_splits
from .diffusion import generate
from .metrics import (effective_length, frechet_distance, mean_autocorrelation, mean_pairwise_distance,
                      nearest_neighbour, rmse)
from . import plots
from .sample import denoising_trajectory
from .utils import deep_update, get_device, load_config, save_json, set_seed


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def by_class(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    return {CLASS_NAMES[c]: x[y == c] for c in range(NUM_CLASSES)}


def cap(x: np.ndarray, n: int, seed: int) -> np.ndarray:
    if len(x) <= n:
        return x
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


class Evaluator:
    def __init__(self, cfg: dict, ckpt: str, device: torch.device):
        self.cfg, self.ec = cfg, cfg["evaluation"]
        self.device = device
        self.out = Path(self.ec["out_dir"])
        self.fig = self.out / "figures"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.model, self.diffusion, self.gcfg, info = load_generator(ckpt, device)
        self.seq_len = self.gcfg["data"]["seq_len"]
        dc = cfg["data"]
        # Mêmes graine et fraction qu'à l'entraînement -> même train / validation. Le test n'a jamais été vu.
        self.s = load_splits(dc["data_dir"], dc["val_fraction"], cfg["seed"])
        m = self.ec["max_ref_per_class"]
        self.train_ref = {c: cap(v, m, 0) for c, v in by_class(self.s.x_train, self.s.y_train).items()}
        self.test_ref = {c: cap(v, m, 1) for c, v in by_class(self.s.x_test, self.s.y_test).items()}
        self.results: dict = {"checkpoint": str(ckpt), "checkpoint_epoch": info.get("epoch"),
                              "counts": {"train": class_counts(self.s.y_train), "test": class_counts(self.s.y_test)}}

    # ----------------------------------------------------------------- génération chronométrée
    def gen(self, labels: np.ndarray, method: str, steps: int, guidance: float, seed: int):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        x = generate(self.model, self.diffusion, labels, self.seq_len, self.device, method, steps, guidance,
                     batch_size=self.ec.get("batch_size_gen", 1024), seed=seed)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        return from_model_space(x.numpy()), dt / max(len(labels), 1)

    # ----------------------------------------------------------------- classifieur de référence
    def fit_reference_classifier(self):
        log("Classifieur de référence entraîné sur les données réelles (sert aux métriques de fidélité)")
        self.clf = train_classifier(self.s.x_train, self.s.y_train, self.device, self.ec["classifier_epochs"], seed=0)
        pred, _ = predict(self.clf, self.s.x_test, self.device)
        rep = classification_report(self.s.y_test, pred, CLASS_NAMES)
        self.results["reference_classifier_test"] = rep
        self.test_feats = {c: predict(self.clf, v, self.device)[1] for c, v in self.test_ref.items()}
        log(f"  test réel : macro-F1 = {rep['macro_f1']:.3f}")
        # Valeurs « réel contre réel » : ce qu'un générateur parfait obtiendrait au mieux
        self.results["real_reference"] = self.fidelity(self.train_ref, label="réel (train) vs réel (test)",
                                                       skip_dcr=True)

    # ----------------------------------------------------------------- métriques de fidélité
    def fidelity(self, synth: dict[str, np.ndarray], label: str = "", skip_dcr: bool = False) -> dict:
        per = {}
        for c, xs in synth.items():
            if len(xs) == 0:
                continue
            k = CLASS_NAMES.index(c)
            pred, feats = predict(self.clf, xs, self.device)
            xr = self.test_ref[c]
            d = {
                "class_consistency": float((pred == k).mean()),
                "frechet": frechet_distance(feats, self.test_feats[c]) if len(xs) > 2 and len(xr) > 2 else float("nan"),
                "mean_rmse": rmse(xs.mean(0), xr.mean(0)),
                "std_rmse": rmse(xs.std(0), xr.std(0)),
                "acf_rmse": rmse(mean_autocorrelation(xs), mean_autocorrelation(xr)),
                "diversity": mean_pairwise_distance(xs),
                "diversity_real": mean_pairwise_distance(xr),
                "length_mean": float(effective_length(xs).mean()),
                "length_mean_real": float(effective_length(xr).mean()),
            }
            d["diversity_ratio"] = d["diversity"] / d["diversity_real"]
            if not skip_dcr:
                dcr, _ = nearest_neighbour(xs, self.train_ref[c], self.device)
                ref, _ = nearest_neighbour(xr, self.train_ref[c], self.device)
                d["dcr_median"] = float(np.median(dcr))
                d["dcr_median_real_test"] = float(np.median(ref))
                d["dcr_ratio"] = d["dcr_median"] / max(d["dcr_median_real_test"], 1e-8)
                d["near_copy_frac"] = float((dcr < np.percentile(ref, 5)).mean())
            per[c] = d
        keys = [k for k in next(iter(per.values())) if isinstance(next(iter(per.values()))[k], float)]
        mean = {k: float(np.nanmean([per[c][k] for c in per])) for k in keys}
        if label:
            log(f"  {label} : cohérence {mean['class_consistency']:.3f} | Fréchet {mean['frechet']:.2f} | "
                f"diversité x{mean['diversity_ratio']:.2f}" +
                ("" if skip_dcr else f" | copies {mean['near_copy_frac']:.3f}"))
        return {"per_class": per, "mean": mean}

    # ----------------------------------------------------------------- réglage principal + figures
    def main_setting(self):
        sc = self.cfg["sampling"]
        n = self.ec["n_per_class"]
        labels = np.repeat(np.arange(NUM_CLASSES), n)
        log(f"Réglage principal : {sc['method'].upper()} {sc['steps']} pas, w = {sc['guidance']}, {n} / classe")
        x, tps = self.gen(labels, sc["method"], sc["steps"], sc["guidance"], seed=0)
        synth = by_class(x, labels)
        np.savez_compressed(self.out / "samples_main.npz", x=x, y=labels)
        res = self.fidelity(synth, "principal")
        res["seconds_per_sample"] = tps
        res["setting"] = dict(sc)
        self.results["main"] = res

        real_show = {c: v[:8] for c, v in self.test_ref.items()}
        plots.plot_beat_grid(synth, self.fig / "synthetic_grid.png", 8,
                             title="Battements synthétiques (non sélectionnés : les 8 premiers de chaque classe)")
        plots.plot_beat_grid(real_show, self.fig / "real_grid.png", 8, title="Battements réels (test)",
                             color=plots.REAL_COLOR)
        plots.plot_real_vs_synth(self.test_ref, synth, self.fig / "real_vs_synthetic.png")
        plots.plot_mean_std(self.test_ref, synth, self.fig / "mean_std.png")
        plots.plot_acf({c: mean_autocorrelation(v) for c, v in self.test_ref.items()},
                       {c: mean_autocorrelation(v) for c, v in synth.items()}, self.fig / "autocorrelation.png")
        # plus proches voisins : 2 exemples par classe, + DCR global
        xs_nn, xr_nn, d_nn, lab_nn, all_dcr, all_ref = [], [], [], [], [], []
        for c, xs in synth.items():
            d, i = nearest_neighbour(xs, self.train_ref[c], self.device)
            r, _ = nearest_neighbour(self.test_ref[c], self.train_ref[c], self.device)
            all_dcr.append(d); all_ref.append(r)
            for k in range(2):
                xs_nn.append(xs[k]); xr_nn.append(self.train_ref[c][i[k]]); d_nn.append(d[k]); lab_nn.append(c)
        plots.plot_nearest_neighbours(np.array(xs_nn), np.array(xr_nn), np.array(d_nn), lab_nn,
                                      self.fig / "nearest_neighbours.png")
        plots.plot_dcr_hist(np.concatenate(all_dcr), np.concatenate(all_ref), self.fig / "dcr_histogram.png")
        tm, ts = self.ec.get("trajectory_method", "ddpm"), self.ec.get("trajectory_steps", 1000)
        for k, c in enumerate(CLASS_NAMES):
            traj = denoising_trajectory(self.model, self.diffusion, k, self.seq_len, self.device, tm, ts,
                                        sc["guidance"], seed=k, n_snapshots=8)
            plots.plot_trajectory(traj, c, self.fig / f"denoising_{c}.png")

    # ----------------------------------------------------------------- expérience 1 : guidage
    def guidance_experiment(self):
        sc, n = self.cfg["sampling"], self.ec["n_per_class"]
        labels = np.repeat(np.arange(NUM_CLASSES), n)
        rows = []
        log("Expérience 1 : échelle de guidage w")
        for w in self.ec["guidance_grid"]:
            x, tps = self.gen(labels, sc["method"], sc["steps"], w, seed=100)
            r = self.fidelity(by_class(x, labels), f"w = {w}")
            rows.append({"guidance": w, **r["mean"], "seconds_per_sample": tps, "per_class": r["per_class"]})
            plots.plot_beat_grid(by_class(x, labels), self.fig / f"grid_guidance_{w:g}.png", 6,
                                 title=f"w = {w:g}")
        self.results["exp_guidance"] = rows
        plots.plot_tradeoff(rows, "guidance", [("class_consistency", "Cohérence de classe ↑"),
                                               ("frechet", "Distance de Fréchet ↓"),
                                               ("diversity_ratio", "Diversité / réel (idéal 1)")],
                            "échelle de guidage w", self.fig / "exp_guidance.png")

    # ----------------------------------------------------------------- expérience 2 : nombre de pas
    def steps_experiment(self):
        n, w = self.ec["n_per_class_steps"], self.ec["steps_guidance"]
        labels = np.repeat(np.arange(NUM_CLASSES), n)
        rows = []
        log(f"Expérience 2 : nombre de pas (w = {w})")
        for steps in self.ec["steps_grid"]:
            method = "ddpm" if steps >= self.diffusion.T else "ddim"
            x, tps = self.gen(labels, method, steps, w, seed=200)
            r = self.fidelity(by_class(x, labels), f"{method.upper()} {steps} pas")
            rows.append({"steps": steps, "method": method, **r["mean"], "seconds_per_sample": tps})
        self.results["exp_steps"] = rows
        plots.plot_tradeoff(rows, "steps", [("frechet", "Distance de Fréchet ↓"),
                                            ("class_consistency", "Cohérence de classe ↑"),
                                            ("seconds_per_sample", "Temps / battement (s) ↓")],
                            "nombre de pas (1000 = DDPM)", self.fig / "exp_steps.png", logx=True)

    # ----------------------------------------------------------------- utilité : TSTR + augmentation
    def utility(self):
        sc = self.cfg["sampling"]
        x_tr, y_tr = self.s.x_train, self.s.y_train
        counts = np.bincount(y_tr, minlength=NUM_CLASSES)
        target, n_tstr = self.ec["augment_target"], self.ec["tstr_n_per_class"]
        need = {c: max(n_tstr, target - counts[c]) for c in range(NUM_CLASSES)}
        labels = np.concatenate([np.full(need[c], c) for c in range(NUM_CLASSES)])
        log(f"Utilité : génération de {len(labels)} battements synthétiques")
        xs, _ = self.gen(labels, sc["method"], sc["steps"], sc["guidance"], seed=300)
        pool = {c: xs[labels == c] for c in range(NUM_CLASSES)}

        def augmented(kind: str, rng):
            xa, ya = [x_tr], [y_tr]
            for c in range(NUM_CLASSES):
                k = target - counts[c]
                if k <= 0:
                    continue
                if kind == "synthetic":
                    xa.append(pool[c][:k])
                else:  # sur-échantillonnage naïf : duplication d'exemples réels
                    xa.append(x_tr[y_tr == c][rng.integers(0, counts[c], k)])
                ya.append(np.full(k, c))
            return np.concatenate(xa), np.concatenate(ya)

        variants = {}
        for seed in self.ec["utility_seeds"]:
            rng = np.random.default_rng(seed)
            sets = {
                "real": (x_tr, y_tr),
                "real+oversampling": augmented("oversampling", rng),
                "real+synthetic": augmented("synthetic", rng),
                "synthetic_only (TSTR)": (np.concatenate([pool[c][:n_tstr] for c in range(NUM_CLASSES)]),
                                          np.repeat(np.arange(NUM_CLASSES), n_tstr)),
            }
            for name, (xa, ya) in sets.items():
                log(f"  graine {seed} — {name} ({len(ya)} exemples)")
                clf = train_classifier(xa, ya, self.device, self.ec["classifier_epochs"], seed=seed)
                rep = classification_report(self.s.y_test, predict(clf, self.s.x_test, self.device)[0], CLASS_NAMES)
                variants.setdefault(name, []).append(rep)
        summary = {}
        for name, reps in variants.items():
            mf = np.array([r["macro_f1"] for r in reps])
            summary[name] = {
                "macro_f1_mean": float(mf.mean()), "macro_f1_std": float(mf.std()),
                "f1_per_class_mean": {c: float(np.mean([r["f1_per_class"][c] for r in reps])) for c in CLASS_NAMES},
                "accuracy_mean": float(np.mean([r["accuracy"] for r in reps])),
                "runs": reps,
            }
            plots.plot_confusion(np.array(reps[0]["confusion_matrix"]), CLASS_NAMES, name,
                                 self.fig / f"confusion_{name.split(' ')[0].replace('+', '_')}.png")
            log(f"  {name:24s} macro-F1 = {mf.mean():.3f} ± {mf.std():.3f}")
        self.results["utility"] = {"augment_target": target, "tstr_n_per_class": n_tstr, "variants": summary}

    # ----------------------------------------------------------------- rapport
    def write(self):
        save_json(self.results, self.out / "metrics.json")
        (self.out / "summary.md").write_text(render_summary(self.results), encoding="utf-8")
        log(f"Résultats écrits dans {self.out}")


def render_summary(r: dict) -> str:
    L = ["# Résultats d'évaluation (générés automatiquement par `src/evaluate.py`)", ""]
    L += [f"Checkpoint : `{r['checkpoint']}` (époque {r.get('checkpoint_epoch')})", ""]
    if "reference_classifier_test" in r:
        L += [f"Classifieur de référence (réel → test réel) : macro-F1 = {r['reference_classifier_test']['macro_f1']:.3f}", ""]
    if "main" in r:
        m = r["main"]
        L += ["## Réglage principal — métriques par classe", "",
              f"Réglage : {m['setting']}, {m['seconds_per_sample'] * 1000:.1f} ms / battement", "",
              "| Classe | Cohérence ↑ | Fréchet ↓ | RMSE moyenne ↓ | RMSE ACF ↓ | Diversité / réel | DCR / réel | Quasi-copies | Longueur synth. / réelle |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c, d in m["per_class"].items():
            L.append(f"| {c} | {d['class_consistency']:.3f} | {d['frechet']:.2f} | {d['mean_rmse']:.4f} | "
                     f"{d['acf_rmse']:.4f} | {d['diversity_ratio']:.2f} | {d['dcr_ratio']:.2f} | {d['near_copy_frac']:.3f} | "
                     f"{d['length_mean']:.0f} / {d['length_mean_real']:.0f} |")
        if "real_reference" in r:
            rr = r["real_reference"]["mean"]
            L.append(f"| *réel train vs test (référence)* | {rr['class_consistency']:.3f} | {rr['frechet']:.2f} | "
                     f"{rr['mean_rmse']:.4f} | {rr['acf_rmse']:.4f} | {rr['diversity_ratio']:.2f} | – | – | – |")
        L.append("")
    if "exp_guidance" in r:
        L += ["## Expérience 1 — échelle de guidage w", "",
              "| w | Cohérence ↑ | Fréchet ↓ | Diversité / réel | Quasi-copies | ms / battement |", "|---|---|---|---|---|---|"]
        for row in r["exp_guidance"]:
            L.append(f"| {row['guidance']:g} | {row['class_consistency']:.3f} | {row['frechet']:.2f} | "
                     f"{row['diversity_ratio']:.2f} | {row['near_copy_frac']:.3f} | {row['seconds_per_sample'] * 1000:.1f} |")
        L.append("")
    if "exp_steps" in r:
        L += ["## Expérience 2 — nombre de pas d'échantillonnage", "",
              "| Méthode | Pas | Cohérence ↑ | Fréchet ↓ | ms / battement |", "|---|---|---|---|---|"]
        for row in r["exp_steps"]:
            L.append(f"| {row['method'].upper()} | {row['steps']} | {row['class_consistency']:.3f} | "
                     f"{row['frechet']:.2f} | {row['seconds_per_sample'] * 1000:.1f} |")
        L.append("")
    if "utility" in r:
        u = r["utility"]
        L += ["## Utilité — classifieur testé sur le test réel", "",
              f"Augmentation : chaque classe complétée jusqu'à {u['augment_target']} exemples ; "
              f"TSTR : {u['tstr_n_per_class']} battements synthétiques par classe.", "",
              "| Jeu d'entraînement | Macro-F1 | " + " | ".join(f"F1 {c}" for c in CLASS_NAMES) + " |",
              "|---|---|" + "---|" * len(CLASS_NAMES)]
        for name, v in u["variants"].items():
            L.append(f"| {name} | {v['macro_f1_mean']:.3f} ± {v['macro_f1_std']:.3f} | " +
                     " | ".join(f"{v['f1_per_class_mean'][c]:.3f}" for c in CLASS_NAMES) + " |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--ckpt", default=None, help="défaut : <training.out_dir>/checkpoints/ema.pt")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--skip", nargs="*", default=[], choices=["guidance", "steps", "utility"],
                   help="parties à sauter (pour aller plus vite)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.data_dir:
        cfg = deep_update(cfg, {"data": {"data_dir": a.data_dir}})
    if a.out_dir:
        cfg = deep_update(cfg, {"evaluation": {"out_dir": a.out_dir}})
    ckpt = a.ckpt or str(Path(cfg["training"]["out_dir"]) / "checkpoints" / "ema.pt")
    set_seed(cfg["seed"])
    ev = Evaluator(cfg, ckpt, get_device(a.device))
    t0 = time.time()
    ev.fit_reference_classifier()
    ev.main_setting()
    ev.write()
    if "guidance" not in a.skip:
        ev.guidance_experiment(); ev.write()
    if "steps" not in a.skip:
        ev.steps_experiment(); ev.write()
    if "utility" not in a.skip:
        ev.utility(); ev.write()
    ev.results["evaluation_time_min"] = round((time.time() - t0) / 60, 2)
    ev.write()


if __name__ == "__main__":
    main()

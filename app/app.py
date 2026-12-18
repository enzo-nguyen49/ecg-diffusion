"""Démo interactive (Gradio) : générer des battements cardiaques synthétiques et regarder le débruitage.

    python app/app.py --ckpt runs/default/checkpoints/ema.pt          # puis ouvrir http://127.0.0.1:7860
    python app/app.py --share                                        # lien public temporaire (Kaggle/Colab)

Avertissement affiché dans l'interface : signaux synthétiques à but pédagogique, sans valeur clinique.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.checkpoint import load_generator  # noqa: E402
from src.data import CLASS_DESCRIPTIONS, from_model_space  # noqa: E402
from src.diffusion import generate  # noqa: E402
from src.sample import denoising_trajectory  # noqa: E402
from src.utils import get_device  # noqa: E402

T_S = np.arange(187) / 125.0


def build_app(ckpt: str, device: torch.device) -> gr.Blocks:
    model, diffusion, cfg, info = load_generator(ckpt, device)
    names, stats = info["class_names"], info["real_stats"] or {}
    seq_len = cfg["data"]["seq_len"]
    choices = [f"{c} — {CLASS_DESCRIPTIONS.get(c, '')}" for c in names]

    def run(class_choice, n, guidance, method, steps, seed, show_real):
        c = class_choice.split(" — ")[0]
        k = names.index(c)
        steps = int(steps) if method == "DDIM" else diffusion.T
        t0 = time.time()
        x = generate(model, diffusion, np.full(int(n), k), seq_len, device, method.lower(), steps,
                     float(guidance), seed=int(seed))
        x = from_model_space(x.numpy())
        dt = time.time() - t0

        fig1, ax = plt.subplots(figsize=(8, 3.6))
        if show_real and c in stats:
            m, s = np.array(stats[c]["mean"]), np.array(stats[c]["std"])
            ax.fill_between(T_S, m - s, m + s, color="#2a6fdb", alpha=0.15, label="réel : moyenne ± écart-type")
            ax.plot(T_S, m, color="#2a6fdb", lw=2)
        for i, xi in enumerate(x):
            ax.plot(T_S, xi, color="#e4572e", lw=0.9, alpha=0.8, label="synthétiques" if i == 0 else None)
        ax.set_xlabel("temps (s)"); ax.set_ylabel("amplitude normalisée"); ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"{int(n)} battements synthétiques de classe {c}")
        ax.legend(frameon=False, fontsize=8)
        fig1.tight_layout()

        traj = denoising_trajectory(model, diffusion, k, seq_len, device, method.lower(), steps, float(guidance),
                                    seed=int(seed), n_snapshots=8)
        fig2, axes = plt.subplots(1, len(traj), figsize=(14, 2.0), sharey=True)
        for a, (t, xt) in zip(np.atleast_1d(axes), traj):
            a.plot(T_S, xt, color="#e4572e" if t == 0 else "#555", lw=0.9)
            a.set_title(f"t = {t}", fontsize=9); a.set_xticks([]); a.set_yticks([]); a.set_ylim(-1.6, 1.6)
        fig2.suptitle("Du bruit gaussien x_T au battement x_0", y=1.06)
        fig2.tight_layout()
        msg = f"{int(n)} battements générés en {dt:.1f} s ({method}, {steps} pas, w = {guidance:g}, graine {int(seed)})."
        return fig1, fig2, msg

    with gr.Blocks(title="ECG synthétiques par diffusion") as demo:
        gr.Markdown(
            "# Battements cardiaques synthétiques — DDPM conditionnel\n"
            "Choisissez un type de battement (classes AAMI du dataset MIT-BIH), puis générez-en de nouveaux "
            "à partir de bruit pur.\n\n"
            "⚠️ **Signaux synthétiques à but pédagogique, sans aucune valeur diagnostique.**")
        with gr.Row():
            with gr.Column(scale=1):
                cls = gr.Dropdown(choices, value=choices[min(3, len(choices) - 1)], label="Classe de battement")
                n = gr.Slider(1, 32, value=8, step=1, label="Nombre de battements")
                w = gr.Slider(0, 6, value=1.0, step=0.5, label="Guidage w (0 = aucun, + = classe plus marquée)")
                method = gr.Radio(["DDIM", "DDPM"], value="DDIM", label="Échantillonneur")
                steps = gr.Slider(10, 500, value=100, step=10, label="Pas DDIM (DDPM utilise toujours 1000 pas)")
                seed = gr.Number(value=0, precision=0, label="Graine aléatoire")
                real = gr.Checkbox(value=True, label="Superposer la forme réelle moyenne")
                btn = gr.Button("Générer", variant="primary")
            with gr.Column(scale=2):
                out1 = gr.Plot(label="Battements générés")
                out2 = gr.Plot(label="Débruitage pas à pas")
                status = gr.Markdown()
        btn.click(run, [cls, n, w, method, steps, seed, real], [out1, out2, status])
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/default/checkpoints/ema.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    ckpt = Path(a.ckpt)
    if not ckpt.exists() and Path("runs/cpu_small/checkpoints/ema.pt").exists():
        print(f"{ckpt} introuvable : utilisation du modèle léger runs/cpu_small/checkpoints/ema.pt")
        ckpt = Path("runs/cpu_small/checkpoints/ema.pt")
    build_app(str(ckpt), get_device(a.device)).launch(share=a.share, server_port=a.port)

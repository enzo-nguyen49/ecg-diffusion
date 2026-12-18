#!/usr/bin/env bash
# Pipeline complet : exploration -> entraînement -> évaluation -> exemples. Usage : scripts/run_all.sh [config] [data_dir]
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
DATA="${2:-data/heartbeat}"
python -m src.eda --data_dir "$DATA" --out results/eda
python -m src.train --config "$CONFIG" --data_dir "$DATA"
python -m src.evaluate --config "$CONFIG" --data_dir "$DATA"
OUT=$(python -c "import sys;sys.path.insert(0,'.');from src.utils import load_config;print(load_config('$CONFIG')['training']['out_dir'])")
python -m src.sample --ckpt "$OUT/checkpoints/ema.pt" --n 12 --guidance 1 --out results/samples

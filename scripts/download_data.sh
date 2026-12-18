#!/usr/bin/env bash
# Télécharge le dataset Kaggle « ECG Heartbeat Categorization » dans data/heartbeat.
# Prérequis : un compte Kaggle et un jeton API (~/.kaggle/kaggle.json), cf. https://www.kaggle.com/docs/api
# Sur Kaggle, inutile : ajoutez le dataset via « Add Input » puis passez --data_dir /kaggle/input.
set -euo pipefail
DEST="${1:-data/heartbeat}"
mkdir -p "$DEST"
kaggle datasets download -d shayanfazeli/heartbeat -p "$DEST" --unzip
ls -lh "$DEST"

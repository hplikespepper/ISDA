#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# ===== Common training settings =====
# You can override these env vars when launching, e.g.:
# CUDA_VISIBLE_DEVICES=3,4 GPUS=2 BATCH_SIZE=16 bash exp_1.sh
: "${CUDA_VISIBLE_DEVICES:=4,5,6,7}"
: "${GPUS:=4}"
: "${BATCH_SIZE:=16}"
: "${NUM_WORKERS:=4}"
: "${EPOCHS:=64}"
: "${DATA_ROOT:=data/DeMo_processed}"
: "${PI_MODE:=motion}"

# Extra Hydra overrides from command line (optional)
EXTRA_ARGS=("$@")

run_exp () {
  local use_refiner="$1"
  local tag="$2"

  echo "============================================================"
  echo "[START] ${tag} | pi_mode=${PI_MODE} | use_refiner=${use_refiner}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  python train_isda.py \
    gpus="${GPUS}" \
    batch_size="${BATCH_SIZE}" \
    num_workers="${NUM_WORKERS}" \
    epochs="${EPOCHS}" \
    datamodule.target.data_root="${DATA_ROOT}" \
    model.target.model.pi_mode="${PI_MODE}" \
    model.target.model.use_refiner="${use_refiner}" \
    output="${tag}" \
    "${EXTRA_ARGS[@]}"

  echo "[DONE] ${tag}"
}

# ===== Serial experiments =====
run_exp False "exp1_refiner_off"
run_exp True "exp1_refiner_on"

echo "All experiments finished."

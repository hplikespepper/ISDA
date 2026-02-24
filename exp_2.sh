#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# ===== Common training settings =====
# You can override these env vars when launching, e.g.:
# CUDA_VISIBLE_DEVICES=3,4 GPUS=2 BATCH_SIZE=16 bash exp_2.sh
: "${CUDA_VISIBLE_DEVICES:=4,5,6,7}"
: "${GPUS:=4}"
: "${BATCH_SIZE:=16}"
: "${NUM_WORKERS:=4}"
: "${EPOCHS:=64}"
: "${DATA_ROOT:=data/DeMo_processed}"

# Extra Hydra overrides from command line (optional)
EXTRA_ARGS=("$@")

run_exp () {
  local motion_mode="$1"
  local tag="$2"

  echo "============================================================"
  echo "[START] ${tag} | motion_mode=${motion_mode}"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  python train_isda.py \
    gpus="${GPUS}" \
    batch_size="${BATCH_SIZE}" \
    num_workers="${NUM_WORKERS}" \
    epochs="${EPOCHS}" \
    datamodule.target.data_root="${DATA_ROOT}" \
    model.target.model.motion_mode="${motion_mode}" \
    model.target.model.use_refiner=False \
    output="${tag}" \
    "${EXTRA_ARGS[@]}"

  echo "[DONE] ${tag}"
}

# ===== Serial experiments =====
run_exp base "exp2_motion_mode_base"
run_exp temporal_attn "exp2_motion_mode_temporal_attn"

echo "All experiments finished."

#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CODE_DIR="${SCRIPT_DIR}"
DATA_ROOT="${PROJECT_ROOT}/Data/Geneplus_MV"
AA_FILE="${PROJECT_ROOT}/Data/AAidx_PCA.txt"
MODEL_ROOT="${PROJECT_ROOT}/Models/DeepLION2-MV"
LOG_ROOT="${PROJECT_ROOT}/Results/DeepLION2-MV/logs"
# ================================================================
# Run all fair-comparison experiments for DeepLION2MVFair
# - 3 fusion modes: hard_pre, residual_pre, residual_after
# - 3 datasets: THCA, LUCA, GICA
# - 4 ablations: seq, seq_vj, seq_fun, seq_vj_fun
# Total: 36 runs
# ================================================================

# -------------------------
# User-configurable paths
# -------------------------

# -------------------------
# User-configurable runtime
# -------------------------
DEVICE="cuda:0"
SEED=2026
SAVE_BY="auc"
LOG_INTERVAL=10
BRANCH_DROPOUT=0.2
VALIDATION=1

# Optional explicit hyperparameters.
# They match the current defaults in test_DeepLION2MV_fair.py,
# but are written here for clarity and reproducibility.
TCR_NUM=100
EPOCH=500
LEARNING_RATE=0.001
DROPOUT=0.4
GATE_HIDDEN_DIM=16
K=0.05
HIDDEN_NUM=10
HEAD_NUM=1

# -------------------------
# Experiment grids
# -------------------------
DATASETS=(THCA LUCA GICA)
FUSION_MODES=(hard_pre residual_pre residual_after)
ABLATION_MODES=(seq_vj_fun seq_vj seq_fun seq)

mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}"

TOTAL=$(( ${#DATASETS[@]} * ${#FUSION_MODES[@]} * ${#ABLATION_MODES[@]} ))
COUNT=0

for ABLATION in "${ABLATION_MODES[@]}"; do
  for FUSION in "${FUSION_MODES[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
      COUNT=$((COUNT + 1))

      DATA_DIR="${DATA_ROOT}/${DATASET}/"
      MODEL_DIR="${MODEL_ROOT}/DeepLION2MVFair_${FUSION}_${DATASET}_${ABLATION}/"
      LOG_FILE="${LOG_ROOT}/log_${DATASET}_${FUSION}_${ABLATION}.log"

      echo "======================================================================" | tee "${LOG_FILE}"
      echo "[${COUNT}/${TOTAL}] DATASET=${DATASET} | FUSION=${FUSION} | ABLATION=${ABLATION}" | tee -a "${LOG_FILE}"
      echo "START_TIME=$(date '+%F %T')" | tee -a "${LOG_FILE}"
      echo "DATA_DIR=${DATA_DIR}" | tee -a "${LOG_FILE}"
      echo "MODEL_DIR=${MODEL_DIR}" | tee -a "${LOG_FILE}"
      echo "LOG_FILE=${LOG_FILE}" | tee -a "${LOG_FILE}"
      echo "SEED=${SEED} | DEVICE=${DEVICE} | SAVE_BY=${SAVE_BY}" | tee -a "${LOG_FILE}"
      echo "======================================================================" | tee -a "${LOG_FILE}"

      mkdir -p "${MODEL_DIR}"

      python "${CODE_DIR}/test_DeepLION2MV_fair.py" \
        --data_dir "${DATA_DIR}" \
        --aa_file "${AA_FILE}" \
        --model_dir "${MODEL_DIR}" \
        --fusion_mode "${FUSION}" \
        --ablation_mode "${ABLATION}" \
        --save_by "${SAVE_BY}" \
        --log_interval "${LOG_INTERVAL}" \
        --branch_dropout "${BRANCH_DROPOUT}" \
        --validation "${VALIDATION}" \
        --seed "${SEED}" \
        --device "${DEVICE}" \
        --tcr_num "${TCR_NUM}" \
        --epoch "${EPOCH}" \
        --learning_rate "${LEARNING_RATE}" \
        --dropout "${DROPOUT}" \
        --gate_hidden_dim "${GATE_HIDDEN_DIM}" \
        --k "${K}" \
        --hidden_num "${HIDDEN_NUM}" \
        --head_num "${HEAD_NUM}" \
        2>&1 | tee -a "${LOG_FILE}"

      echo "END_TIME=$(date '+%F %T')" | tee -a "${LOG_FILE}"
      echo "[DONE] DATASET=${DATASET} | FUSION=${FUSION} | ABLATION=${ABLATION}" | tee -a "${LOG_FILE}"
      echo | tee -a "${LOG_FILE}"
    done
  done
done

echo "All ${TOTAL} experiments finished."

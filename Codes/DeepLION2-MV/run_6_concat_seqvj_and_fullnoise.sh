#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CODE_DIR="${SCRIPT_DIR}"
DATA_ROOT="${PROJECT_ROOT}/Data/Geneplus_MV"
AA_FILE="${PROJECT_ROOT}/Data/AAidx_PCA.txt"
MODEL_ROOT="${PROJECT_ROOT}/Models/DeepLION2-MV"
LOG_ROOT="${PROJECT_ROOT}/Results/DeepLION2-MV/logs"
SUMMARY_ROOT="${PROJECT_ROOT}/Results/DeepLION2-MV/summaries"

# ================================================================
# Run 6 concat_pre experiments with ratio-based perturbation script
# 1) clean concat_pre on seq_vj for THCA/LUCA/GICA
# 2) fully perturbed concat_pre on seq_vj_fun for THCA/LUCA/GICA
#    where vj_shuffle_ratio=1.0 and fun_shuffle_ratio=1.0
# ================================================================

# -------------------------
# User-configurable paths
# -------------------------

# -------------------------
# Runtime settings
# -------------------------
DEVICE="cuda:0"
SEED=2026
SAVE_BY="auc"
LOG_INTERVAL=10
BRANCH_DROPOUT=0.2
VALIDATION=1

# Explicit hyperparameters
TCR_NUM=100
EPOCH=500
LEARNING_RATE=0.001
DROPOUT=0.4
GATE_HIDDEN_DIM=16
K=0.05
HIDDEN_NUM=10
HEAD_NUM=1

DATASETS=(THCA LUCA GICA)
mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}" "${SUMMARY_ROOT}"

run_one() {
  local dataset="$1"
  local ablation="$2"
  local vj_ratio="$3"
  local fun_ratio="$4"
  local tag="$5"

  local data_dir="${DATA_ROOT}/${dataset}/"
  local model_dir="${MODEL_ROOT}/DeepLION2MVFairCtrl_concat_pre_${dataset}_${ablation}_${tag}/"
  local log_file="${LOG_ROOT}/log_${dataset}_concat_pre_${ablation}_${tag}.log"
  local summary_json="${SUMMARY_ROOT}/summary_${dataset}_concat_pre_${ablation}_${tag}.json"

  mkdir -p "${model_dir}"

  echo "======================================================================" | tee "${log_file}"
  echo "DATASET=${dataset} | FUSION=concat_pre | ABLATION=${ablation} | TAG=${tag}" | tee -a "${log_file}"
  echo "START_TIME=$(date '+%F %T')" | tee -a "${log_file}"
  echo "VJ_RATIO=${vj_ratio} | FUN_RATIO=${fun_ratio}" | tee -a "${log_file}"
  echo "MODEL_DIR=${model_dir}" | tee -a "${log_file}"
  echo "SUMMARY_JSON=${summary_json}" | tee -a "${log_file}"
  echo "======================================================================" | tee -a "${log_file}"

  python "${CODE_DIR}/test_DeepLION2MV_fair_ratio.py" \
    --data_dir "${data_dir}" \
    --aa_file "${AA_FILE}" \
    --model_dir "${model_dir}" \
    --fusion_mode concat_pre \
    --ablation_mode "${ablation}" \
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
    --vj_shuffle_ratio "${vj_ratio}" \
    --fun_shuffle_ratio "${fun_ratio}" \
    --summary_json "${summary_json}" \
    2>&1 | tee -a "${log_file}"

  echo "END_TIME=$(date '+%F %T')" | tee -a "${log_file}"
  echo "[DONE] DATASET=${dataset} | FUSION=concat_pre | ABLATION=${ablation} | TAG=${tag}" | tee -a "${log_file}"
  echo | tee -a "${log_file}"
}

# ------------------------------------------------
# 1) clean concat_pre on seq_vj for 3 datasets
# ------------------------------------------------
for dataset in "${DATASETS[@]}"; do
  run_one "${dataset}" "seq_vj" "0.0" "0.0" "clean"
done

# ------------------------------------------------
# 2) fully perturbed concat_pre on seq_vj_fun for 3 datasets
# ------------------------------------------------
for dataset in "${DATASETS[@]}"; do
  run_one "${dataset}" "seq_vj_fun" "1.0" "1.0" "vjNoise1.0_funNoise1.0"
done

echo "All 6 concat_pre experiments finished."

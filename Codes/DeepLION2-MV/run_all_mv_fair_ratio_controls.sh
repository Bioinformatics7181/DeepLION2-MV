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
# Batch runner for ratio-based control experiments of DeepLION2MVFair
#
# This script is designed for the control studies discussed in Chapter 5:
#   1) clean baselines of candidate fusion models
#   2) V/J noise-ratio sweep
#   3) function noise-ratio sweep
#   4) optional joint-noise sweep
#
# Default setting focuses on seq_vj_fun because the purpose is to test
# robustness of the final multi-view model rather than rerun all ablations.
# ================================================================

# -------------------------
# User-configurable paths
# -------------------------

# -------------------------
# Runtime configuration
# -------------------------
DEVICE="cuda:0"
SEED=2026
SAVE_BY="auc"
LOG_INTERVAL=10
BRANCH_DROPOUT=0.2
VALIDATION=1

# Explicit hyperparameters for reproducibility
TCR_NUM=100
EPOCH=500
LEARNING_RATE=0.001
DROPOUT=0.4
GATE_HIDDEN_DIM=16
K=0.05
HIDDEN_NUM=10
HEAD_NUM=1
ABLATION_MODE="seq_vj_fun"

# -------------------------
# Experiment grids
# -------------------------
DATASETS=(THCA LUCA GICA)
BASELINE_FUSIONS=(residual_pre hard_pre concat_pre)
ROBUST_FUSIONS=(residual_pre hard_pre)
RATIOS=(0.0 0.25 0.5 0.75 1.0)
JOINT_RATIOS=(0.25 0.5 0.75 1.0)

# Toggle sections: 1=run, 0=skip
RUN_CLEAN_BASELINES=1
RUN_VJ_SWEEP=1
RUN_FUN_SWEEP=1
RUN_JOINT_SWEEP=1

mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}" "${SUMMARY_ROOT}"

run_one() {
  local dataset="$1"
  local fusion="$2"
  local ablation="$3"
  local vj_ratio="$4"
  local fun_ratio="$5"
  local tag="$6"

  local data_dir="${DATA_ROOT}/${dataset}/"
  local model_dir="${MODEL_ROOT}/DeepLION2MVFairCtrl_${fusion}_${dataset}_${ablation}_${tag}/"
  local log_file="${LOG_ROOT}/log_${dataset}_${fusion}_${ablation}_${tag}.log"
  local summary_json="${SUMMARY_ROOT}/summary_${dataset}_${fusion}_${ablation}_${tag}.json"

  mkdir -p "${model_dir}"

  {
    echo "======================================================================"
    echo "START_TIME=$(date '+%F %T')"
    echo "DATASET=${dataset} | FUSION=${fusion} | ABLATION=${ablation} | TAG=${tag}"
    echo "VJ_RATIO=${vj_ratio} | FUN_RATIO=${fun_ratio}"
    echo "DATA_DIR=${data_dir}"
    echo "MODEL_DIR=${model_dir}"
    echo "SUMMARY_JSON=${summary_json}"
    echo "SEED=${SEED} | DEVICE=${DEVICE} | SAVE_BY=${SAVE_BY}"
    echo "======================================================================"
  } | tee "${log_file}"

  python "${CODE_DIR}/test_DeepLION2MV_fair_ratio.py" \
    --data_dir "${data_dir}" \
    --aa_file "${AA_FILE}" \
    --model_dir "${model_dir}" \
    --fusion_mode "${fusion}" \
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

  {
    echo "END_TIME=$(date '+%F %T')"
    echo "[DONE] DATASET=${dataset} | FUSION=${fusion} | TAG=${tag}"
    echo
  } | tee -a "${log_file}"
}

# ================================================================
# Section A. Clean baselines
# ================================================================
if [[ "${RUN_CLEAN_BASELINES}" == "1" ]]; then
  for fusion in "${BASELINE_FUSIONS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      run_one "${dataset}" "${fusion}" "${ABLATION_MODE}" "0.0" "0.0" "clean"
    done
  done
fi

# ================================================================
# Section B. V/J ratio sweep
# ================================================================
if [[ "${RUN_VJ_SWEEP}" == "1" ]]; then
  for fusion in "${ROBUST_FUSIONS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      for ratio in "${RATIOS[@]}"; do
        tag="vjNoise${ratio}_funNoise0"
        run_one "${dataset}" "${fusion}" "${ABLATION_MODE}" "${ratio}" "0.0" "${tag}"
      done
    done
  done
fi

# ================================================================
# Section C. Function ratio sweep
# ================================================================
if [[ "${RUN_FUN_SWEEP}" == "1" ]]; then
  for fusion in "${ROBUST_FUSIONS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      for ratio in "${RATIOS[@]}"; do
        tag="vjNoise0_funNoise${ratio}"
        run_one "${dataset}" "${fusion}" "${ABLATION_MODE}" "0.0" "${ratio}" "${tag}"
      done
    done
  done
fi

# ================================================================
# Section D. Joint ratio sweep
# ================================================================
if [[ "${RUN_JOINT_SWEEP}" == "1" ]]; then
  for fusion in "${ROBUST_FUSIONS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      for ratio in "${JOINT_RATIOS[@]}"; do
        tag="vjNoise${ratio}_funNoise${ratio}"
        run_one "${dataset}" "${fusion}" "${ABLATION_MODE}" "${ratio}" "${ratio}" "${tag}"
      done
    done
  done
fi

echo "All requested control experiments finished."

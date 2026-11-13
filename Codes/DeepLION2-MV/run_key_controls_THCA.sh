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
# Run 9 key control experiments
# 1) concat_pre clean on THCA/LUCA/GICA
# 2) residual_pre with full V/J+Function corruption on THCA/LUCA/GICA
# 3) hard_pre with full V/J+Function corruption on THCA/LUCA/GICA
# Total: 9 runs
# ================================================================


DEVICE="cuda:0"
SEED=2026
SAVE_BY="auc"
LOG_INTERVAL=10
BRANCH_DROPOUT=0.2
VALIDATION=1

TCR_NUM=100
EPOCH=500
LEARNING_RATE=0.001
DROPOUT=0.4
GATE_HIDDEN_DIM=16
K=0.05
HIDDEN_NUM=10
HEAD_NUM=1
ABLATION_MODE="seq_vj_fun"

DATASETS=(THCA)

mkdir -p "${MODEL_ROOT}" "${LOG_ROOT}" "${SUMMARY_ROOT}"

run_one() {
  local dataset="$1"
  local fusion="$2"
  local vj_ratio="$3"
  local fun_ratio="$4"
  local tag="$5"

  local data_dir="${DATA_ROOT}/${dataset}/"
  local model_dir="${MODEL_ROOT}/DeepLION2MVFairCtrl_${fusion}_${dataset}_${ABLATION_MODE}_${tag}/"
  local log_file="${LOG_ROOT}/log_${dataset}_${fusion}_${ABLATION_MODE}_${tag}.log"
  local summary_json="${SUMMARY_ROOT}/summary_${dataset}_${fusion}_${ABLATION_MODE}_${tag}.json"

  mkdir -p "${model_dir}"

  {
    echo "======================================================================"
    echo "START_TIME=$(date '+%F %T')"
    echo "DATASET=${dataset} | FUSION=${fusion} | ABLATION=${ABLATION_MODE} | TAG=${tag}"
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
    --ablation_mode "${ABLATION_MODE}" \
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

# 1) concat_pre clean
for dataset in "${DATASETS[@]}"; do
  run_one "${dataset}" "concat_pre" "0.0" "0.0" "clean"
done

# 2) residual_pre full corruption
for dataset in "${DATASETS[@]}"; do
  run_one "${dataset}" "residual_pre" "1.0" "1.0" "vjNoise1.0_funNoise1.0"
done

# 3) hard_pre full corruption
for dataset in "${DATASETS[@]}"; do
  run_one "${dataset}" "hard_pre" "1.0" "1.0" "vjNoise1.0_funNoise1.0"
done

echo "All requested experiments finished."

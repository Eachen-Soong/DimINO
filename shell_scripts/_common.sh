#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

ensure_prepared_dataset() {
  local pipeline_config="$1"
  shift
  local required_files=("$@")
  local mode="${PREPARE_DATASET:-auto}"
  local need_prepare=0

  case "${mode}" in
    1|true|TRUE|yes|YES)
      need_prepare=1
      ;;
    0|false|FALSE|no|NO)
      need_prepare=0
      ;;
    auto|AUTO|"")
      for relpath in "${required_files[@]}"; do
        if [[ ! -f "${PROJECT_ROOT}/${relpath}" ]]; then
          need_prepare=1
          break
        fi
      done
      ;;
    *)
      echo "Unsupported PREPARE_DATASET=${mode}. Use auto, 1, or 0." >&2
      return 1
      ;;
  esac

  if [[ "${need_prepare}" -eq 1 ]]; then
    (cd "${PROJECT_ROOT}" && "${PYTHON_BIN}" scripts/prepare_task_data.py --config "${pipeline_config}")
  else
    for relpath in "${required_files[@]}"; do
      if [[ ! -f "${PROJECT_ROOT}/${relpath}" ]]; then
        echo "Missing prepared dataset file: ${relpath}" >&2
        echo "Set PREPARE_DATASET=1 or PREPARE_DATASET=auto to generate it." >&2
        return 1
      fi
    done
  fi
}

run_train_and_optional_eval() {
  local dataset_name="$1"
  local model_name="$2"
  local mode_name="$3"
  local train_config="$4"
  local eval_config="${5:-}"
  local gpu_id="${6:-}"

  if [[ -n "${gpu_id}" ]]; then
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
  fi

  local script_dir
  script_dir="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
  local dataset_dir
  dataset_dir="$(cd "${script_dir}/.." && pwd)"
  local prepare_script="${dataset_dir}/prepare_data.sh"

  if [[ -f "${prepare_script}" ]]; then
    bash "${prepare_script}"
  fi

  (cd "${PROJECT_ROOT}" && "${PYTHON_BIN}" train.py --config "${train_config}")

  if [[ -n "${eval_config}" ]]; then
    (cd "${PROJECT_ROOT}" && "${PYTHON_BIN}" scripts/verify_sti.py \
      --config "${eval_config}" \
      --checkpoint "runs/${dataset_name}/${model_name}/${mode_name}/latest/best.pt" \
      --output "runs/${dataset_name}/${model_name}/${mode_name}/latest/scaling_eval.yaml")
  fi
}

run_compare_checkpoints() {
  local checkpoint_a="$1"
  local checkpoint_b="$2"
  local output_path="$3"
  local label_a="${4:-}"
  local label_b="${5:-}"
  local horizon="${6:-}"
  local sample_index="${7:-0}"
  local show_errors="${8:-1}"

  local output_dir
  output_dir="$(dirname "${output_path}")"
  mkdir -p "${PROJECT_ROOT}/${output_dir}"

  local cmd=(
    "${PYTHON_BIN}" scripts/compare_checkpoints.py
    --checkpoint-a "${checkpoint_a}"
    --checkpoint-b "${checkpoint_b}"
    --output "${output_path}"
    --sample-index "${sample_index}"
  )

  if [[ -n "${label_a}" ]]; then
    cmd+=(--label-a "${label_a}")
  fi
  if [[ -n "${label_b}" ]]; then
    cmd+=(--label-b "${label_b}")
  fi
  if [[ -n "${horizon}" ]]; then
    cmd+=(--horizon "${horizon}")
  fi

  case "${show_errors}" in
    0|false|FALSE|no|NO)
      cmd+=(--hide-errors)
      ;;
  esac

  (cd "${PROJECT_ROOT}" && "${cmd[@]}")
}

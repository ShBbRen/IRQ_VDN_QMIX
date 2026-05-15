#!/usr/bin/env bash

set -e

# 在这里统一配置要运行的 policy、seed 和 gpu
POLICIES=("iql" "vdn" "qmix")
SEEDS=("0" "1" "2")
GPUS=("0" "1" "2")
ENV_NAME="${ARL_CONDA_ENV:-arl}"

validate_policy() {
    local policy="$1"
    [[ "${policy}" == "iql" || "${policy}" == "vdn" || "${policy}" == "qmix" ]]
}

if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME}"
fi

run_one() {
    local policy="$1"
    local seed="$2"
    local gpu_id="$3"
    echo "Running policy=${policy}, seed=${seed}, gpu=${gpu_id}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python code/main.py --policy="${policy}" --seed="${seed}"
}

for policy in "${POLICIES[@]}"; do
    if ! validate_policy "${policy}"; then
        echo "Invalid policy: ${policy}"
        exit 1
    fi
done

for seed in "${SEEDS[@]}"; do
    if ! [[ "${seed}" =~ ^-?[0-9]+$ ]]; then
        echo "seed must be an integer, got: ${seed}"
        exit 1
    fi
done

for gpu_id in "${GPUS[@]}"; do
    if ! [[ "${gpu_id}" =~ ^[0-9]+$ ]]; then
        echo "gpu must be a non-negative integer, got: ${gpu_id}"
        exit 1
    fi
done

if [[ "${#SEEDS[@]}" -ne "${#GPUS[@]}" ]]; then
    echo "SEEDS and GPUS must have the same length."
    exit 1
fi

echo "Launching ${#POLICIES[@]} policies for each seed on GPUs: ${GPUS[*]}"

pids=()
for i in "${!SEEDS[@]}"; do
    seed="${SEEDS[$i]}"
    gpu_id="${GPUS[$i]}"
    for policy in "${POLICIES[@]}"; do
        run_one "${policy}" "${seed}" "${gpu_id}" &
        pids+=($!)
    done
done

wait "${pids[@]}"

echo "All tasks finished."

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

tasks=()
for policy in "${POLICIES[@]}"; do
    for seed in "${SEEDS[@]}"; do
        tasks+=("${policy}:${seed}")
    done
done

run_batch() {
    local batch=("$@")
    local pids=()
    local i

    for i in "${!batch[@]}"; do
        local task="${batch[$i]}"
        local gpu_id="${GPUS[$i]}"
        local policy="${task%%:*}"
        local seed="${task##*:}"

        run_one "${policy}" "${seed}" "${gpu_id}" &
        pids+=($!)
    done

    wait "${pids[@]}"
}

echo "Launching ${#tasks[@]} tasks across GPUs: ${GPUS[*]}"

group_size=${#GPUS[@]}
for ((start=0; start<${#tasks[@]}; start+=group_size)); do
    batch=("${tasks[@]:start:group_size}")
    run_batch "${batch[@]}"
done

echo "All tasks finished."

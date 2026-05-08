#!/usr/bin/env bash

set -e

POLICY="${1:-iql}"
SEED="${2:-0}"
ENV_NAME="${ARL_CONDA_ENV:-arl}"

if [[ "${POLICY}" != "iql" && "${POLICY}" != "vdn" && "${POLICY}" != "qmix" && "${POLICY}" != "all" ]]; then
    echo "Usage: bash run.sh [iql|vdn|qmix|all] [seed]"
    exit 1
fi

if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME}"
fi

run_one() {
    local policy="$1"
    local seed="$2"
    echo "Running policy=${policy}, seed=${seed}"
    python code/main.py --policy="${policy}" --seed="${seed}"
}

if [[ "${POLICY}" == "all" ]]; then
    run_one iql "${SEED}"
    run_one vdn "${SEED}"
    run_one qmix "${SEED}"
else
    run_one "${POLICY}" "${SEED}"
fi

#!/usr/bin/env bash

set -e

POLICY="${1:-all}"
SIGNAL="${2:-TERM}"

if [[ "${POLICY}" != "iql" && "${POLICY}" != "vdn" && "${POLICY}" != "qmix" && "${POLICY}" != "all" ]]; then
    echo "Usage: bash stop.sh [iql|vdn|qmix|all] [TERM|KILL]"
    exit 1
fi

find_pids() {
    if [[ "${POLICY}" == "all" ]]; then
        pgrep -f 'code/main.py' || true
    else
        pgrep -f "code/main.py.*--policy=${POLICY}|--policy=${POLICY}.*code/main.py" || true
    fi
}

PIDS="$(find_pids)"

if [[ -z "${PIDS}" ]]; then
    echo "No matching training process found for policy=${POLICY}"
    exit 0
fi

echo "Stopping policy=${POLICY}, signal=${SIGNAL}, pid(s): ${PIDS}"
kill -"${SIGNAL}" ${PIDS}
sleep 1

REMAINING="$(find_pids)"
if [[ -n "${REMAINING}" && "${SIGNAL}" == "TERM" ]]; then
    echo "Still running after SIGTERM, escalating to SIGKILL for pid(s): ${REMAINING}"
    kill -KILL ${REMAINING}
fi

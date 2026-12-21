#!/usr/bin/env bash
set -euo pipefail
lab=$(cd "$(dirname "$0")" && pwd)
run=${1:?Usage: bash bench.sh RUN_DIRECTORY}
venv=${VLLM_ENV:-"$lab/../.venv"}
client=("$venv/bin/python" "$lab/traffic.py" "$run" --port "${PORT:-18056}")
"${client[@]}" fit --sessions 8
"${client[@]}" knee --sessions 16
"${client[@]}" pressure --sessions 24
"${client[@]}" mixed --sessions 18 --concurrency 4
"${client[@]}" burst --sessions 16 --concurrency 16 --initial 10240 --turns 2 --output 128
"${client[@]}" trace --sessions 32 --concurrency 4 --turns 9 --output 16 --seed 7 --lengths "$lab/holdout.csv"

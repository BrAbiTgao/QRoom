#!/usr/bin/env bash
# Start only on an idle physical GPU. Keep the vLLM checkout untouched.
set -euo pipefail
lab=$(cd "$(dirname "$0")" && pwd)
gpu=${GPU:-3}
run=${1:?Usage: bash serve.sh NEW_RUN_DIRECTORY}
venv=${VLLM_ENV:-"$lab/../.venv"}
site="$venv/lib/python3.13/site-packages"
model=${MODEL:?Set MODEL to the local Qwen3-4B checkpoint directory}
[[ $gpu =~ ^[0-9]+$ && -x "$venv/bin/python" && -f "$model/config.json" ]] || exit 1
pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ -n "$pids" || "$free" -lt 40960 ]]; then
    echo "GPU $gpu busy or below 40 GiB free; not starting." >&2
    exit 1
fi
mkdir -p "$(dirname "$run")"
mkdir "$run"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export VIRTUAL_ENV="$venv" CUDA_HOME="$site/nvidia/cu13"
export PATH="$venv/bin:$CUDA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONPATH="$lab" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=3
export VLLM_NCCL_SO_PATH="$site/nvidia/nccl/lib/libnccl.so.2"
# Greedy workload; avoid compiling the optional top-k/top-p sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
export TORCHINDUCTOR_COMPILE_THREADS=3
probe=()
blocks=${KV_BLOCKS:-8191}
seqs=${APC_MAX_SEQS:-16}
[[ $seqs =~ ^[1-9][0-9]*$ ]] || exit 1
[[ $blocks =~ ^[1-9][0-9]*$ ]] || exit 1
# Qwen3-4B BF16, 16 tokens per page, TP=1. Include the null page.
kv_bytes=$(( (blocks + 1) * 2359296 ))
export APC_FEEDBACK="$(realpath "$run")/feedback.csv"
if [[ -n ${APC_P11_NONCE:-} ]]; then
    export APC_P11_RESULTS="$(realpath "$run")/engine.jsonl"
    probe=(--scheduler-cls p11_probe.BenchmarkScheduler)
elif [[ ${TRACE:-1} == 1 ]]; then
    export APC_TRACE="$(realpath "$run")/engine.jsonl"
    probe=(--scheduler-cls apc_probe.TracingScheduler)
elif [[ ${APC_POLICY:-lru} != lru ]]; then
    probe=(--scheduler-cls apc_probe.PolicyScheduler)
fi
exec "$venv/bin/python" -m vllm.entrypoints.cli.main serve "$model" \
    --host 127.0.0.1 --port "${PORT:-18056}" --served-model-name apc-qwen \
    --dtype bfloat16 --max-model-len 32768 --max-num-seqs "$seqs" --block-size 16 \
    --kv-cache-memory-bytes "$kv_bytes" --max-num-batched-tokens "${BUDGET:-2048}" \
    --enable-prefix-caching --enable-chunked-prefill --async-scheduling \
    --enable-prompt-tokens-details --disable-uvicorn-access-log "${probe[@]}"

#!/bin/bash
# Serve Inkling-2-Mini (with vision) on 2x AMD Radeon AI PRO R9700 (gfx1201) with the r7 engine
# (vLLM PR #70848 + packaging commit). Verified best config: TP=2, DSpark depth 4, util 0.90,
# 131072 context, max-num-seqs 8, prefix caching on, HIP graphs on, ACT_QUANT unset, <=4 images/request.
#
# Required:
#   MODEL_DIR=/path/to/Inkling-2-Mini   local checkpoint directory (mounted read-only at /model)
# Optional:
#   IMAGE        (default aeon-local/aeon-vllm-ultimate-rocm:inkling2-r7-pr70848-dev-2026-12-07)
#   NAME         container name           (default inkling-r7)
#   HOST         bind address             (default 127.0.0.1)
#   PORT         port                     (default 8000)
#   SERVED_NAME  served model name        (default Inkling-2-Mini)
#   API_KEY_FILE file holding the API key (default: unset = no auth; use a key if HOST is not loopback)
#   CACHE_DIR    Triton cache dir         (default ./.triton-cache)
#   DEPTH        DSpark draft tokens 0..7 (default 4; 0 = no speculative decoding)
#   UTIL         gpu-memory-utilization   (default 0.90)
#   MAXLEN       max model len            (default 131072)
#   SEQS         max num seqs             (default 8)
#   GPUS         visible GPU ids          (default 0,1)
#   RENDER_GID   render group id          (default: gid of /dev/kfd)
#   VIDEO_GID    video group id           (default: gid of /dev/dri/renderD128)
#
# The image entrypoint unsets PYTORCH_*_ALLOC_CONF, so expandable_segments stays off. Do not set it.
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the Inkling-2-Mini checkpoint directory}"
IMAGE=${IMAGE:-aeon-local/aeon-vllm-ultimate-rocm:inkling2-r7-pr70848-dev-2026-12-07}
NAME=${NAME:-inkling-r7}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SERVED_NAME=${SERVED_NAME:-Inkling-2-Mini}
CACHE_DIR=${CACHE_DIR:-$PWD/.triton-cache}
DEPTH=${DEPTH:-4}
UTIL=${UTIL:-0.90}
MAXLEN=${MAXLEN:-131072}
SEQS=${SEQS:-8}
GPUS=${GPUS:-0,1}
RENDER_GID=${RENDER_GID:-$(stat -c %g /dev/kfd)}
VIDEO_GID=${VIDEO_GID:-$(stat -c %g /dev/dri/renderD128 2>/dev/null || stat -c %g /dev/dri)}
[[ "$DEPTH" =~ ^[0-7]$ ]] || { echo "DEPTH must be 0..7 (Inkling-2 DSpark limit on ROCm)" >&2; exit 2; }

AUTH=()
if [ -n "${API_KEY_FILE:-}" ]; then AUTH=(--api-key "$(cat "$API_KEY_FILE")"); fi
SPEC=()
if [ "$DEPTH" -gt 0 ]; then
  SPEC=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":$DEPTH,\"draft_sample_method\":\"probabilistic\"}")
fi

mkdir -p "$CACHE_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --network host \
  --device /dev/kfd --device /dev/dri --group-add "$RENDER_GID" --group-add "$VIDEO_GID" \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ipc=host --shm-size 16g \
  -e HIP_VISIBLE_DEVICES="$GPUS" -e ROCR_VISIBLE_DEVICES="$GPUS" \
  -e VLLM_ROCM_USE_AITER=0 -e HSA_ENABLE_SDMA=0 -e GPU_MAX_HW_QUEUES=1 \
  -e NCCL_P2P_DISABLE=1 -e VLLM_NO_USAGE_STATS=1 \
  -v "$MODEL_DIR":/model:ro -v "$CACHE_DIR":/root/.cache/triton \
  "$IMAGE" /model --served-model-name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${AUTH[@]}" \
  --tensor-parallel-size 2 --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" \
  --gpu-memory-utilization "$UTIL" --max-logprobs 1000 \
  --enable-prefix-caching --disable-custom-all-reduce \
  --limit-mm-per-prompt '{"image":4}' \
  --override-generation-config '{"max_new_tokens": 8192}' \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  "${SPEC[@]}" >/dev/null

echo "started $NAME (depth=$DEPTH util=$UTIL); waiting for /health ..."
for i in $(seq 1 180); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' "http://$HOST:$PORT/health")" = 200 ] && break
  sleep 10
done
curl -s -o /dev/null -w "health %{http_code}\n" "http://$HOST:$PORT/health"
docker logs "$NAME" 2>&1 | grep -E "GPU KV cache size|Maximum concurrency|Available KV cache" | tail -3 || true

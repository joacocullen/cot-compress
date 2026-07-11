#!/bin/bash
# Corre DENTRO del contenedor Apptainer (vLLM). Levanta el servidor OpenAI-compatible
# en localhost, espera readiness y ejecuta el comando del experimento ($RUN_CMD).
#
# Variables esperadas (las setea el .sbatch):
#   MODEL     repo id o ruta del modelo (resuelto desde el hf_cache montado, offline)
#   PORT      puerto del servidor (def 8000)
#   TP        tensor-parallel-size (def 1)
#   MAXLEN    max-model-len (def 8192)
#   GPU_UTIL  gpu-memory-utilization (def 0.92)
#   RUN_CMD   comando python del experimento (ej: "python3 experiments/run_primary.py ...")
set -euo pipefail

: "${MODEL:?falta MODEL}"
: "${RUN_CMD:?falta RUN_CMD}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
MAXLEN="${MAXLEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.92}"
DTYPE="${DTYPE:-bfloat16}"   # usar float16 en T4 (c2/c3), bfloat16 en A100/L4 (c4/c6)
REASONING_PARSER="${REASONING_PARSER:-}"
if [[ -z "$REASONING_PARSER" && "$MODEL" == *"DeepSeek-R1"* ]]; then
  REASONING_PARSER="deepseek_r1"
elif [[ -z "$REASONING_PARSER" && "$MODEL" == *"Qwen3.6"* ]]; then
  REASONING_PARSER="qwen3"
fi

EXTRA_ARGS=()
if [[ -n "$REASONING_PARSER" ]]; then
  EXTRA_ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi

echo "[serve] vLLM serve MODEL=$MODEL TP=$TP MAXLEN=$MAXLEN DTYPE=$DTYPE PORT=$PORT"
vllm serve "$MODEL" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAXLEN" \
  --dtype "$DTYPE" \
  --gpu-memory-utilization "$GPU_UTIL" \
  "${EXTRA_ARGS[@]}" \
  --trust-remote-code &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "[serve] esperando readiness del servidor..."
OPENAI_BASE_URL="http://localhost:${PORT}/v1" python3 - <<'PY'
import os, sys
from cotmem.serving.client import wait_for_server
ok = wait_for_server(os.environ["OPENAI_BASE_URL"], timeout=1800)
print("[serve] servidor listo" if ok else "[serve] TIMEOUT esperando al servidor")
sys.exit(0 if ok else 1)
PY

echo "[run] $RUN_CMD"
export OPENAI_BASE_URL="http://localhost:${PORT}/v1"
eval "$RUN_CMD"
echo "[run] terminado."

#!/bin/bash
# Smoke test: valida contenedor + hf_cache + vLLM con 1 generación del 7B en c6.
#SBATCH -J cotmem_smoke
#SBATCH -o /share/data3/jcullen/logs/%j-cotmem-smoke.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH -w c6
#SBATCH -t 00:30:00

set -euo pipefail
USER_DIR=/share/data3/jcullen
MODEL="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

"${USER_DIR}/bin/apptainer-patched" exec --nv \
  --bind "${USER_DIR}:${USER_DIR}" \
  --bind "${USER_DIR}/hf_cache:/root/.cache/huggingface" \
  --env HF_HOME=/root/.cache/huggingface \
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env MODEL="${MODEL}" \
  "${USER_DIR}/containers/vllm.sif" \
  python3 - <<'PY'
import os, vllm
from vllm import LLM, SamplingParams
print("vLLM", vllm.__version__)
llm = LLM(model=os.environ["MODEL"], dtype="bfloat16", max_model_len=4096,
          gpu_memory_utilization=0.85, trust_remote_code=True)
out = llm.generate(["Resolvé: 12*52 = ?  Pensá paso a paso."],
                   SamplingParams(temperature=0.6, max_tokens=256))
print("OUTPUT:", out[0].outputs[0].text[:400])
PY

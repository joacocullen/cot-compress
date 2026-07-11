# Setup local con llama.cpp (Linux / Mac / Windows)

Camino para correr los experimentos en **cualquier PC con ~8GB de VRAM y 32GB de
RAM**, sin vLLM ni cluster. Sirve un Qwen 3.6 MoE con llama.cpp y el harness le
habla por la API OpenAI-compatible (el backend `vllm` de `cotmem` es un cliente
HTTP genérico — no requiere vLLM).

Validado en Windows 11 + RTX 3070 8GB + 32GB RAM (2026-07-03): ~15 tok/s de
generación, contexto 128k.

## 1. Instalar llama.cpp

- **Windows**: `winget install ggml.llamacpp` (build Vulkan, sirve para NVIDIA/AMD).
- **Mac**: `brew install llama.cpp` (backend Metal automático).
- **Linux**: release binario de [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases)
  (variante CUDA o Vulkan según GPU), o compilar.

Versión de referencia: `b9852`. Necesita soporte de Qwen 3.6 (híbrido
atención+Mamba) — cualquier build de 2026 lo tiene.

## 2. Descargar el modelo (16.8 GB)

```
https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf
```

Usar **exactamente ese archivo** (`UD-Q3_K_XL`) para que las corridas del equipo
sean comparables. Es un MoE de 35B con 3B activos: los expertos van a RAM y solo
la atención/KV a la GPU, por eso entra en 8GB de VRAM.

> Este modelo NO es la línea del cluster (27B denso FP8). Los resultados locales
> son para debug/exploración/pilotos; la evidencia del paper sale del cluster.

La consola Pro también ofrece un perfil local alternativo
`Qwen3.5-27B.Q4_K_M.gguf` (16.540.267.968 bytes), denso y más lento, para
comparar calidad de producto. No reemplaza esta referencia histórica: las
corridas con distinto modelo o quant quedan explícitamente incompatibles para
análisis pareado.

## 3. Servir

El mismo comando en los tres OS:

```bash
llama-server -m Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf \
  --n-cpu-moe 99 -ngl 99 -c 131072 \
  --port 8080 --host 127.0.0.1 \
  --jinja --reasoning-format none
```

- `--jinja` y `--reasoning-format none` son **obligatorios**: habilitan los
  `chat_template_kwargs` (Preserve Thinking) y dejan el `<think>` crudo en el
  content, que es lo que parsea el extractor de `cotmem`.
- `-c 131072` asume ~8GB de VRAM (usa ~6.1GB). Con menos: `-c 65536` (~4.7GB)
  o `-c 32768` (~4GB). Nota: los configs con `max_context_tokens: 110000`
  asumen 128k; bajarlo en proporción si se reduce `-c`.
- **NO** usar `--reasoning-preserve` (el harness controla preserve por request)
  ni `repeat_penalty`/`dry_multiplier` (Qwen 3.6 degenera a emojis).
- Listo cuando `curl http://localhost:8080/health` devuelve `{"status":"ok"}`.

## 4. Datos

```bash
cd cot-memory-science
# MTR-Bench (repo oficial completo, incluye game_handlers.py):
python scripts/setup/download_mtr_bench.py --out-dir data/mtr_bench/upstream_local --manifest data/mtr_bench/manifest.json
# GSM8K para la familia sharded_reasoning:
python -c "
from datasets import load_dataset; import json, os
os.makedirs('data/gsm8k', exist_ok=True)
ds = load_dataset('openai/gsm8k', 'main', split='test')
open('data/gsm8k/test.jsonl','w',encoding='utf-8').writelines(
    json.dumps({'question': r['question'], 'answer': r['answer']})+'\n' for r in ds)
"
```

## 5. Correr

```bash
cd cot-memory-science
export OPENAI_BASE_URL="http://localhost:8080/v1"
export PYTHONPATH="src:../cot-compress-system/src"      # Windows: "src;..\cot-compress-system\src"
export GSM8K_DIR="data/gsm8k"                            # para sharded_reasoning
export COTMEM_TRANSCRIPT_DIR="results/<mi-out>/transcripts"  # opcional: guarda TODAS las conversaciones

# PT binario agentico sobre MTR (elegir categoria en el config):
python experiments/run_preserve_thinking.py --config configs/preserve_thinking_mtr_llamacpp.yaml --out results/<mi-out>

# Piloto v2 (sharded_reasoning + manipulation check):
python experiments/run_primary.py --config configs/pilot_v2_llamacpp.yaml --out results/<mi-out-2>
```

Reglas de siempre: `--out` nuevo por corrida; validar primero con `--dry-run --limit 1`.

## 6. Qué se loguea

- `results.jsonl`: por turno, incluye diagnósticos de loops (`loop_detected`,
  `loop_retries`, `loop_resolved`) y `exit_reason`
  (`success`/`timeout`/`context_budget`/`invalid_action`).
- `COTMEM_TRANSCRIPT_DIR` activa el dump completo de conversaciones
  (`transcripts.jsonl`): mensajes exactos, respuesta cruda, usage y `timings`
  de llama.cpp (`prompt_n` = tokens no cacheados → mide el KV cache hit real
  por request, clave para el costo cache-aware).

## 7. Anti-loop

Los modelos thinking de Qwen en greedy (`temperature: 0.0`) rumian: la doc de
Qwen lo advierte. El harness lo maneja por config (`loop_retries: 2`,
`retry_temperatures: [0.6, 0.9]`): detecta la rumiación en el `<think>` y
re-tira **ese turno** con sampling. En el piloto resolvió 30/35 loops, casi
todos con el primer retry a 0.6.

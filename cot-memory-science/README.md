# cot-memory-science

Harness experimental del TP. Aca viven los benchmarks, runners, metricas,
figuras y scripts para producir evidencia sobre memoria de razonamiento entre
turnos.

## Capa Pro

La nueva capa científica local vive en `src/cotmem/pro/`. Agrega un schema v2
separado, `message_history_v3`, matriz atómica/reanudable, métricas pareadas con
gates de fidelity, worker JSONL por benchmark y reporte determinístico
HTML/Markdown/ZIP. No modifica la semántica de los runners legacy.

El contrato completo, incluidos el spec del worker, modelo fijado por SHA,
presets y estado honesto de Terminal-Bench, está en
[`docs/pro-scientific-layer.md`](docs/pro-scientific-layer.md).

En Pro, Terminal-Bench usa el checkout oficial fijado `1a6ffa9`, Docker y un
agente cargado por `--agent-import-path`; readiness queda bloqueada hasta
verificar commit, daemon, hook y `message_history_v3`. El runner legacy de abajo
se conserva separado y no se promueve automáticamente a evidencia Pro.

La idea: comparar distintas formas de persistir el CoT previo entre turnos:

- `full_cot`: reinyecta todo el razonamiento.
- `structured`: reinyecta una representacion estructurada.
- `summary`: reinyecta un resumen.
- `caveman`: reinyecta razonamiento telegrafico.
- `answer_only`: reinyecta solo la respuesta final.
- `discard`: no reinyecta memoria experimental.

Tambien hay un piloto binario para Qwen 3.x Preserve Thinking:

- `visible_history`: historial visible normal.
- `preserve_thinking`: historial con reasoning previo preservado por template.

## Que leer

- [`../catchup.md`](../catchup.md): estado actual y que esta pendiente.
- [`../docs/running-experiments.md`](../docs/running-experiments.md): comandos
  de corrida.
- [`../docs/results-debugging.md`](../docs/results-debugging.md): como mirar
  resultados.
- [`PROTOCOL_V2.md`](PROTOCOL_V2.md): protocolo corregido para no repetir los
  errores del primer harness.
- [`configs/README.md`](configs/README.md): que config usar.

## Estructura

| Path | Rol |
|---|---|
| `src/cotmem/tasks/` | Adaptadores de benchmarks: paper_math, MTR, StructFlow y sondas. |
| `src/cotmem/runner/` | Logica multiturno: generar, extraer CoT, comprimir, reinyectar. |
| `src/cotmem/sweep.py` | Barrido normal de estrategias, reanudable. |
| `src/cotmem/preserve_thinking.py` | Barrido binario Preserve Thinking vs historial visible. |
| `src/cotmem/metrics/` | Performance, tokens, utilidad futura, CIs y diagnosticos. |
| `src/cotmem/analysis/` | Figuras y analisis post-run. |
| `experiments/` | Entry points reproducibles. |
| `configs/` | Configs para smoke, MLX, vLLM, MTR y Preserve Thinking. |
| `data/` | Fixtures chicos versionados y datos locales ignorados por git. |
| `results/` | Outputs locales ignorados por git. |

Cada condicion es una eleccion de la funcion `c(.)` del pipeline. Las
estrategias se definen en el [nucleo compartido](../cot-compress-system/), no
aca.

## Pipeline

```
   por cada turno N:
     salida   = modelo(contexto_N)
     cot, ans = extract(salida)              # extraction (compartido)
     c        = compress(cot, strategy)      # compression (compartido) = c(·)
     contexto_{N+1} = prompt_{N+1} ⊕ c(cot_N) ⊕ ans_N
```

Implementado en [`src/cotmem/runner/multiturn.py`](src/cotmem/runner/multiturn.py).

## Familias de tareas disponibles

- `reasoning_probe`: sharding artificial de GSM8K con etiquetas `[R1]`, `[R2]`.
  Sigue disponible como diagnóstico, pero no es el camino primario para medir
  sharding estilo paper.
- `paper_math`: usa los shards Math/GSM8K oficiales de *Lost in Conversation*
  (`data/lost_in_conversation/math_gsm8k_shards.jsonl`). El runner revela un
  shard por turno; el historial visible de shards es común a todas las
  condiciones y lo que varía es la memoria experimental `c(CoT)`.
- `mtr_bench`: benchmark multiturno nativo con bucle acción-feedback. El adapter
  usa `game_handlers.py` del repo oficial descargado localmente, así que puede
  correr los juegos reales sin reimplementar la lógica. Como el upstream de
  MTR-Bench no declara licencia, ese checkout queda en
  `data/mtr_bench/upstream_local/`, ignorado por git; en el repo solo queda un
  fixture compatible y el downloader.
- `tool_sandbox`: slice local inspirado en ToolSandbox para testear escenarios
  agénticos de herramientas con estado, dependencias implícitas, aclaraciones y
  evaluación por hitos. No es el benchmark oficial de Apple; queda como probe
  controlado y offline-testable para Preserve Thinking.
- `tool_sandbox_official`: adapter sobre el ToolSandbox oficial de Apple. Usa
  los escenarios, herramientas, estado y evaluador upstream desde
  `data/tool_sandbox/upstream_local/` (ignorado por git), con un agente Qwen local
  y un usuario simulado determinístico para no depender de un LLM externo al
  principio. Reporta `similarity`, `milestone_similarity`, `minefield_similarity`,
  rutas a `conversation.json`/`pretty_print.txt`, y métricas pareadas
  `visible_history` vs `preserve_thinking`.
- `tau2_bench`: adapter para tau2/τ³-bench, pensado para dominio `mock` primero
  y luego `airline`/`retail` cuando el entorno Python 3.12+ esté listo.
- `terminal_bench`: adapter legacy para el CLI oficial fijado. Parsea resultados
  oficiales y puede lanzar el CLI si el runtime Docker/deps está disponible;
  su metadata declara `pt_supported=false`, por lo que no sustituye al broker
  Pro con custom agent.

## Corrida minima sin modelo

```bash
cd cot-memory-science
export PYTHONPATH=src:../cot-compress-system/src
python -m pytest tests/ -q
python experiments/run_primary.py \
  --config configs/paper_math_smoke_local.yaml \
  --dry-run \
  --limit 2 \
  --out results/smoke-paper-local
```

## Preserve Thinking y ToolSandbox

Una vez por maquina, bajar Apple ToolSandbox oficial a una carpeta local
ignorada por git:

```bash
cd cot-memory-science
export PYTHONPATH=src:../cot-compress-system/src
../.venv/bin/python scripts/setup_tool_sandbox_official.py \
  --install-deps \
  --python ../.venv/bin/python
```

Smokes Preserve Thinking sin cargar modelo:

```bash
cd cot-memory-science
export PYTHONPATH=src:../cot-compress-system/src
python experiments/run_preserve_thinking.py \
  --config configs/preserve_thinking_tool_sandbox_official_mlx_local.yaml \
  --benchmarks tool_sandbox_official \
  --dry-run \
  --limit 1 \
  --out /tmp/cot-tool-sandbox-official-smoke
python experiments/run_preserve_thinking.py \
  --config configs/preserve_thinking_all_mlx_local.yaml \
  --benchmarks paper_math,mtr_bench,tool_sandbox_official \
  --dry-run \
  --limit 1 \
  --out /tmp/cot-all-smoke
```

Harness agéntico común para ToolSandbox oficial, tau2 y Terminal-Bench:

```bash
cd cot-memory-science
export PYTHONPATH=src:../cot-compress-system/src
python experiments/run_agentic_pt.py \
  --config configs/agentic_qwen36_all.yaml \
  --benchmarks tool_sandbox_official,tau2_bench,terminal_bench \
  --dry-run \
  --limit 1 \
  --out /tmp/cot-agentic-all-smoke
```

Corrida real chica enfocada en ToolSandbox:

```bash
cd cot-memory-science
export PYTHONPATH=src:../cot-compress-system/src
python experiments/run_agentic_pt.py \
  --config configs/agentic_qwen36_tool_sandbox.yaml \
  --benchmarks tool_sandbox_official \
  --out results/agentic_qwen36_tool_sandbox_smoke
```

El harness escribe `runs.jsonl`, `metrics.json` y
`agentic_pt_overview.png/pdf`. La decisión de no usar DeepAgents como núcleo por
default está documentada en
[`docs/deepagents-evaluation.md`](docs/deepagents-evaluation.md).

## Corridas reales

- Mac/MLX: usar [`../docs/setup-mac-mlx.md`](../docs/setup-mac-mlx.md).
- Linux/vLLM: usar [`../docs/setup-linux-vllm.md`](../docs/setup-linux-vllm.md).
- Google Cloud/vLLM: usar
  [`../docs/setup-google-cloud-vllm.md`](../docs/setup-google-cloud-vllm.md).
- Modelos activos: ver [`../docs/models.md`](../docs/models.md).
- Nuevo foco agentico: ver
  [`../docs/agentic-harness.md`](../docs/agentic-harness.md).

Siempre usar un `--out` nuevo para no mezclar resultados viejos con resultados
nuevos.

## Estado de resultados

El primer run grande y los primeros resultados MTR son diagnosticos, no evidencia
final. Los arreglos recientes agregaron diagnosticos MTR tanto al piloto binario
Preserve Thinking como al sweep normal de estrategias. Ver
[`../catchup.md`](../catchup.md).

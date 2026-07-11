# CoT-Compress Pro: contrato científico local

`cotmem.pro` es una capa nueva y versionada. No cambia los runners históricos:
sus filas siguen sirviendo como diagnóstico, pero no se convierten
silenciosamente a evidencia Pro.

## Versiones y unidad experimental

- Artifact/schema: `protocol_version: 2`.
- Intervención de memoria: `message_history_v3`.
- Unidad reanudable: `benchmark × task_id × strategy × seed`.
- Unidad pareada: `benchmark × task_id × seed` (`group_id`).
- Baseline inicial: `answer_only`.

El manifest congela modelo, revisión y SHA del GGUF, flags de llama.cpp, commits
de benchmarks, task IDs reales, estrategias, custom code/digest, seeds y
presupuestos. Una corrida existente solo se reanuda si el manifest y la matriz
son byte-equivalentes en contenido canónico.

El modelo validado inicial no apunta a `main`:

| Campo | Valor |
|---|---|
| Modelo | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q3_K_XL` |
| Revision | `d671c14ca65dc18b36542f62fe3cac78d9e942ed` |
| Tamaño | `16845511648` bytes |
| SHA-256 GGUF | `a832b9689925f1bd335bbe985cdfb06c36bf2cf268f4f8f6eceafa3ceb515617` |

## `message_history_v3`

System, user, tool results y scaffolding requerido por tool calls se preservan.
Solo cambia la memoria natural previa del assistant:

- `full_cot`: respuesta visible más `reasoning_content` completo.
- `structured`, `summary`, `caveman`, `custom:*`: respuesta visible y reasoning
  transformado. El compresor recibe reasoning, estrategia y metadata; nunca la
  respuesta final.
- `answer_only`: respuesta visible sin reasoning.
- `discard`: elimina turnos naturales del assistant y conserva únicamente
  mensajes necesarios para tool-call scaffolding, con contenido vacío.

`preserve_thinking` se normaliza a `full_cot`; `visible_history`, a
`answer_only`. No existe fallback con tags `<think>`. Antes de correr, el gate
de template inyecta un canary solo en `reasoning_content` y verifica su
presencia/ausencia en `/apply-template` según el brazo.

## Catálogo y presets

`cotmem.pro.catalog.get_catalog()` expone los cuatro benchmarks, las seis
estrategias canónicas, commits y presets.

- ToolSandbox y τ² tienen task IDs exactos versionados.
- MTR `smoke` usa `fixture-bitquery-1`.
- MTR `validated` no inventa IDs: expresa el selector
  `information_query, limit=10, sample_seed=0`. El setup debe enumerar el
  checkout fijado y llamar `materialize_preset(...)`; esos IDs recién entonces
  se guardan en el manifest.
- `full` también exige materialización desde el checkout instalado.

## Artifact directory

`AtomicArtifactStore` escribe:

```text
manifest.json             configuración/provenance inmutable
matrix.json               orden de brazos congelado
cells/<cell_id>.json      commit atómico; fuente de verdad
runs.jsonl                snapshot determinístico reconstruible
turns.jsonl               detalle por turno reconstruible
model_calls.jsonl         tokens/timings/cache por actor
events.jsonl              log operacional append-only y replayable
metrics.json              snapshot científico
report.md
report.html               standalone, sin red ni JavaScript
report_bundle.zip         bundle reproducible con hashes
figures/*.svg             gráficos accesibles y determinísticos
```

Cada celda se escribe a un temporal, se hace `fsync` y se publica con
`os.replace`. Un reinicio no repite una celda completa. Los claims de PIDs
muertos se recuperan; un PID vivo nunca se roba.

## Worker por celda

Entrypoint que usa el scheduler:

```bash
.runtime/envs/<benchmark>/bin/python -m cotmem.pro.worker \
  --spec /ruta/cell_spec.json
```

Envelope `schema_version: 1`:

```json
{
  "schema_version": 1,
  "manifest": {"protocol_version": 2},
  "cell": {
    "id": "cell_...",
    "run_id": "run_...",
    "group_id": "grp_...",
    "ordinal": 0,
    "benchmark": "mtr_bench",
    "task_id": "fixture-bitquery-1",
    "strategy": {"id": "answer_only"},
    "seed": 0,
    "execution_mode": "real",
    "artifact_dir": "/.../worker_cells/cell_..."
  },
  "out_dir": "/.../run_...",
  "mode": "real",
  "adapter_hook": "cotmem.pro.real_adapters:make_mtr_adapter"
}
```

`stdout` contiene solo JSONL:

```json
{"type":"cell_started","sequence":2,"timestamp":"...","run_id":"...","cell_id":"...","payload":{}}
{"type":"heartbeat","sequence":3,"timestamp":"...","run_id":"...","cell_id":"...","payload":{"state":"running"}}
{"type":"cell_result","sequence":4,"timestamp":"...","run_id":"...","cell_id":"...","payload":{"result":{}}}
```

La última línea es siempre `cell_result`. El resultado incluye aliases planos
para la UI (`strategy_id`, `fidelity_pass`, `first_turn_trace_hash`,
`prompt_tokens`, `completion_tokens`, `total_tokens`, `cache_n`, `prompt_n`,
`latency_ms`) y conserva además los bloques tipados completos.

El CLI batch anterior sigue disponible para desarrollo offline:

```bash
python -m cotmem.pro.worker --manifest experiment.json --out /tmp/pro-run --mode fake
```

## Adapters reales y fakes

El fake determinístico cubre los cuatro benchmarks para tests E2E, pero todas
sus filas declaran `synthetic=true` y el reporte queda `Solo diagnóstico`.

MTR y ToolSandbox tienen brokers built-in y no requieren una variable ni un
wrapper manual:

```bash
python -m cotmem.pro.worker --spec /ruta/cell_spec.json
```

El worker elige automáticamente:

```text
mtr_bench             -> cotmem.pro.brokers.mtr:make_adapter
tool_sandbox_official -> cotmem.pro.brokers.toolsandbox:make_adapter
```

Ambos hacen todas las llamadas de agente y compresor a
`llama_cpp.model_broker_url` del manifest (por defecto
`http://127.0.0.1:8010/api/research/internal/model/chat`). Antes de generar
validan un canary nativo contra `/apply-template`. El turno 0 usa
`freeze_first_turn=true`: el control plane lo persiste por `group_id`, lo
reproduce para los demás brazos y rechaza un prompt o sampling diferente.

Las seis estrategias canónicas pasan por `message_history_v3`. Las custom se
ejecutan en un subproceso con timeout; su `llm_call` usa actor `compressor`,
`think=false` y recibe solo instrucción+reasoning. La respuesta visible del
agente nunca entra al prompt del compresor.

- Con el checkout MTR fijado, el adapter usa los handlers/evaluadores upstream.
  Sin checkout, solo `fixture-bitquery-1` corre un loop interactivo real y queda
  `scientific_evidence=false`.
- Con ToolSandbox instalado, usa `play_and_evaluate` y similarity/milestones/
  minefields oficiales. Sin checkout, `cellular_off` se mapea al fixture local
  stateful (tools + milestones) y también queda fuera de evidencia.

`probe_adapters()` reporta ambos built-ins como `pro_ready`, pero la readiness
de evidencia debe además exigir el checkout oficial. El fixture verifica el
producto, no reemplaza el benchmark.

### τ² y Terminal-Bench built-in

`tau2_bench` tiene un broker Pro built-in. Conserva `get_tasks`,
`TextRunConfig`, `run_single_task` y `reward_info.reward` del checkout oficial
fijado. Reemplaza únicamente los dos participantes LLM: agente y user-sim usan,
en serie, `/api/research/internal/model/chat`; sus tokens quedan atribuidos a
los actores `agent`, `compressor` y `user_sim`.

La transición inicial del user-sim se captura una vez por grupo pareado y se
reproduce después de reiniciar el entorno en cada brazo. El primer request del
agente usa además `freeze_first_turn=true`, por lo que el control plane rechaza
un prompt o sampling distinto. Todo reasoning del agente se conserva como
`reasoning_content` nativo y pasa por `message_history_v3`; el user-sim no
recibe la intervención experimental.

El factory no ejecuta un comando configurado por ambiente. Se bloquea sin
fallback si el worker no usa Python `>=3.12,<3.14`, falta el checkout
`d8e915f7f46b56af9b14d5d0544ccc9fd5d71009`, el commit difiere, faltan
dependencias o `tau2` se importó desde otro path.

El corte validado de airline usa reward oficial DB+COMMUNICATE. Si una tarea
del preset completo incluye `NL_ASSERTION`, el evaluator oficial se conserva
pero su llamada LLM se enruta al mismo Qwen mediante el broker global, con
actor `judge`, `think=false`, JSON Schema estricto y tokens/latencia separados.
No se llama a GPT-4.1 por debajo de la mesa ni se omite ese componente del
reward; una salida incompleta o con expectativas alteradas invalida la celda.

Terminal-Bench tiene ahora un broker built-in bajo
`cotmem.pro.brokers.terminal:make_adapter`. Usa el hook oficial fijado
`--agent-import-path` del commit `1a6ffa9` para cargar
`CoTCompressTerminalAgent`; no modifica el runner legacy. Cada brazo arranca el
harness oficial con un contenedor nuevo, hace agente y compresor a través del
model broker único, aplica `message_history_v3` antes del siguiente paso y deja
el score exclusivamente en manos del parser pytest oficial.

El turno cero usa instrucción + prompt estable, sin hostname ni container ID.
Así el control plane puede congelarlo por `group_id`, reproducir la misma
respuesta entre brazos y bloquear un hash o sampling distinto. Un timeout mata
el grupo de procesos y ejecuta `docker compose down` acotado al project name de
la celda; no toca contenedores ajenos.

Readiness exige simultáneamente checkout exacto `1a6ffa9`, tarea smoke
`original-tasks/hello-world`, Python del worker, Docker accesible y que el
`AgentFactory` oficial importe la clase y apruebe una prueba mecánica de las
seis estrategias. Recién entonces el handshake declara
`details.custom_agent_hook_verified=true` y `pt_supported=true`. Cada fila
vuelve a probar la reinyección en un segundo paso y debe guardar
`metadata.pt_supported=true`; que el CLI termine no alcanza.

El adapter CLI histórico permanece intacto y sigue escribiendo
`pt_supported=false`. La evidencia Pro nunca promueve esas filas ni sustituye
un timeout/error por el CoT original.

Nota de versión: el commit fijado pertenece al repositorio oficial
`laude-institute/terminal-bench` y al layout `original-tasks`. Su README deriva
Terminal-Bench 2.0 hacia Harbor; por eso el catálogo dice “Terminal-Bench
(official pinned)” y no afirma que este adapter sea Harbor 2.0.

## Métricas y reporte

Solo entran al headline filas `status=ok` con fidelity completo. Errores,
timeouts y truncamientos quedan visibles, pero `null` jamás se convierte a
cero.

- Score/success oficial por benchmark; nunca se promedian escalas entre
  benchmarks.
- Score por 1k tokens y tokens separados por `agent`, `compressor` y
  `user_sim`.
- TTFT, prefill, decode, wall time, compresión y contexto pico.
- Cache ponderado: `Σcache_n / Σ(cache_n + prompt_n)`.
- Cobertura pareada explícita.
- Bootstrap percentil pareado por clusters de `task_id`; seeds permanecen
  dentro de la tarea.
- McNemar exacto headline solo para el seed primario preregistrado. Todos los
  seeds aparecen aparte como sensibilidad.
- Fidelity/template/leaks/primer hash, loops, invalid/repeated actions y
  fallbacks.

`build_report_bundle(...)` genera Markdown, HTML standalone, SVGs y ZIP desde
`metrics.json`; no calcula cifras dentro del texto y no usa un LLM. Una futura
narrativa de Qwen debe consumir el fact sheet y no reemplazar este reporte
determinístico.

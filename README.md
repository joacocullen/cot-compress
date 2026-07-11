# CoT-Compress · v2 "Pro" (beta)

Entrega ingenieril del TP final de NLP: una aplicación de chat local que **no
descarta el razonamiento (chain-of-thought) del modelo entre turnos, sino que
lo comprime y lo reinyecta como memoria** en los turnos siguientes.

> Esta rama (`v2`) es la versión beta **CoT-Compress Pro**: conserva todo lo de
> `main` (el Playground de chat) y agrega una consola local de investigación
> para correr y comparar benchmarks agénticos de forma reproducible. La
> versión estable está en `main`.

El sistema corre modelos de pesos abiertos (Qwen) localmente, muestra el
*thinking* en vivo token a token, y permite elegir —y hasta programar— la
estrategia de compresión de memoria que se usa entre turnos.

## Qué hace

- **Chat local con thinking visible.** Backend FastAPI con streaming NDJSON +
  frontend React/Vite. Backends de serving intercambiables: MLX (Mac Apple
  Silicon), Ollama (Linux/Mac/Windows) y un backend fake para tests.
- **Memoria de razonamiento comprimida.** Al terminar cada respuesta, el
  razonamiento del turno se comprime con la estrategia elegida
  (`full_cot`, `structured`, `summary`, `caveman`, `answer_only`, `discard`) y
  se reinyecta en el historial del turno siguiente. La UI muestra el
  razonamiento original y el comprimido lado a lado, con el cambio porcentual
  de tokens.
- **Estrategias custom programables.** Un mini editor de código (CodeMirror)
  en el sidebar permite escribir `compress(reasoning: str) -> str` en Python;
  esa función puede llamar a `llm_call(instruction)` para transformar el
  razonamiento con el mismo modelo activo. El código corre en un subproceso
  aislado con timeout y kill real.
- **Consola Pro de investigación (esta rama).** SPA multipágina
  (`/experiments`, `/runs`, `/compare`, `/setup`, `/playground`) sobre un
  control plane persistente (SQLite): construye matrices de experimentos,
  corre los benchmarks (MTR-Bench, ToolSandbox, τ²-bench, Terminal-Bench) en
  workers aislados con checkouts y entornos fijados por commit, transmite
  eventos por SSE, y genera resultados y reportes trazables. Usa `llama.cpp`
  con perfiles GGUF fijados por revisión, tamaño y SHA-256
  (Qwen3.6-35B-A3B UD-Q3_K_XL y Qwen3.5-27B Q4_K_M).

## Estructura

| Ruta | Qué es |
|---|---|
| [`cot-compress-system/`](cot-compress-system/) | El paquete Python (`cotcompress`) + el frontend: chat, control plane Pro y API. |
| [`cot-memory-science/`](cot-memory-science/) | El paquete `cotmem`: brokers y workers de benchmarks que la consola Pro instala en entornos aislados, más fixtures de datos. |
| [`docs/cot-compress-pro.md`](docs/cot-compress-pro.md) | **Runbook completo de la consola Pro**: setup de llama.cpp, perfiles de modelo, preparación de benchmarks y flujo de investigación. |
| [`RUNBOOK.md`](RUNBOOK.md) | Guía operativa paso a paso de la demo básica + arranque rápido de la Pro. |
| [`cot-compress-system/README.md`](cot-compress-system/README.md) | Detalle de milestones, componentes y decisiones de diseño. |
| [`cot-compress-system/ARCHITECTURE.md`](cot-compress-system/ARCHITECTURE.md) | Arquitectura del sistema. |

## Quickstart

Probar el núcleo (compresión + extracción + API + control plane) sin modelo:

```bash
python -m pip install -e "cot-compress-system[dev]" -e "cot-memory-science[dev]"
python -m pytest cot-compress-system/tests/ -q
```

Para correr el chat con un modelo local, seguir el [RUNBOOK](RUNBOOK.md). Para
la consola Pro completa (benchmarks reales sobre llama.cpp), seguir
[`docs/cot-compress-pro.md`](docs/cot-compress-pro.md).

## Ramas

- **`main`**: la demo estable (Milestones 1–3): chat + estrategias de memoria
  + estrategias custom programables.
- **`v2`** (esta rama): **CoT-Compress Pro** (beta), que suma la consola local
  de investigación descripta arriba. Ver
  [`docs/cot-compress-pro.md`](docs/cot-compress-pro.md).

## Contexto

Este repo es la parte de producto del TP. La pregunta científica (qué
estrategia de compresión conviene y cuánto afecta performance, tokens y
estabilidad) se estudia en un trabajo aparte; acá esa idea se vuelve un sistema
usable de punta a punta.

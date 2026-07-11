# CoT-Compress

Entrega ingenieril del TP final de NLP: una aplicación de chat local que **no
descarta el razonamiento (chain-of-thought) del modelo entre turnos, sino que
lo comprime y lo reinyecta como memoria** en los turnos siguientes.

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

## Estructura

| Ruta | Qué es |
|---|---|
| [`cot-compress-system/`](cot-compress-system/) | El paquete Python (`cotcompress`) + el frontend. Todo el código vive acá. |
| [`RUNBOOK.md`](RUNBOOK.md) | Guía operativa paso a paso: instalación, cómo levantar backend y frontend, verificación y troubleshooting. |
| [`cot-compress-system/README.md`](cot-compress-system/README.md) | Detalle de milestones, componentes y decisiones de diseño. |
| [`cot-compress-system/ARCHITECTURE.md`](cot-compress-system/ARCHITECTURE.md) | Arquitectura del sistema. |

## Quickstart

Probar el núcleo (compresión + extracción + API) sin modelo:

```bash
python -m pip install -e "cot-compress-system[dev]"
python -m pytest cot-compress-system/tests/ -q
```

Para correr el chat completo con un modelo local, seguir el
[RUNBOOK](RUNBOOK.md).

## Ramas

- **`main`**: la demo estable (Milestones 1–3): chat + estrategias de memoria
  + estrategias custom programables.
- **`v2`**: **CoT-Compress Pro** (beta), una consola local de investigación que
  agrega un control plane persistente para diseñar, ejecutar, monitorear y
  comparar corridas de benchmarks agénticos (MTR-Bench, ToolSandbox, τ²-bench,
  Terminal-Bench) sobre `llama.cpp`, con workers aislados, eventos SSE en vivo
  y reportes reproducibles. Ver el README y `docs/cot-compress-pro.md` de esa
  rama.

## Contexto

Este repo es la parte de producto del TP. La pregunta científica (qué
estrategia de compresión conviene y cuánto afecta performance, tokens y
estabilidad) se estudia en un trabajo aparte; acá esa idea se vuelve un sistema
usable de punta a punta.

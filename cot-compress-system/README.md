# cot-compress-system

Parte de producto/prototipo del TP: un proxy OpenAI-compatible que guarda memoria
de razonamiento comprimida entre turnos.

La parte cientifica del TP (que vive en el repo de investigacion) mide que
estrategia conviene. Este paquete es donde esa estrategia se vuelve producto:
extraer CoT, comprimirlo, guardarlo por conversacion y reinyectarlo en requests
siguientes.

## Estado

La parte ingenieril se construye por milestones (ver `ROADMAP.md`):

- **Milestone 1 (hecho):** chat local (`frontend/` + `POST /api/chat`) contra un
  modelo chico, con el *thinking* visible en vivo y streaming token a token.
  Backends de serving reales: MLX (Mac) y Ollama (Windows/Mac/Linux). Sin
  compresion todavia.
- **Milestone 2 (hecho):** sidebar para elegir la estrategia de memoria del
  demo. Cada mensaje nuevo reutiliza las compresiones ya calculadas y completa
  cualquier cache historico faltante antes de reconstruir el historial real
  `user -> assistant -> user`. Cada compresion queda asociada como memoria
  interna al mensaje `assistant` que la produjo; nunca se atribuye al usuario. Al
  terminar la respuesta, el frontend llama a `POST /api/compress` con la ultima
  estrategia elegida y guarda inmediatamente la memoria del turno nuevo. La UI
  muestra las pestanas "Original" + comprimida, el cambio porcentual de tokens
  aproximados y un aviso si hubo fallback. El cache vive en el estado del
  frontend (no en el servidor).
- **Milestone 3 (hecho):** estrategia de compresion custom. El usuario escribe
  `compress(reasoning: str) -> str` en un mini editor de codigo (CodeMirror) en
  el sidebar; esa funcion puede llamar a `llm_call(instruction: str) -> str`
  para transformar el razonamiento con el modelo activo. `llm_call` adjunta el
  CoT actual automaticamente y pide devolver solo el texto transformado. Corre
  en un subproceso aparte (`multiprocessing`,
  contexto `spawn`) con timeout y kill real — no es un sandbox de seguridad
  (dev tool local de un solo usuario), solo evita que un script colgado
  bloquee el server. El timeout normal es de 60 segundos; si el codigo usa
  `llm_call`, se extiende a 180 segundos mas un pequeno margen para modelos
  locales lentos (`COTCOMPRESS_CUSTOM_TIMEOUT` y
  `COTCOMPRESS_CUSTOM_LLM_TIMEOUT` permiten ajustarlos). La salida del modelo
  usa un bloque delimitado y el servidor conserva solamente el razonamiento
  transformado, descartando explicaciones meta. Las instrucciones que piden
  codigo Morse usan un codificador deterministico local: producir miles de
  puntos y rayas con el LLM es lento, expande tokens y no aporta calidad.
  Para el resto, `llm_call` hace un loopback HTTP a
  `POST /internal/llm_call` porque el modelo (MLX en particular) vive cargado
  en el proceso principal.
- Implementado y testeado (desde antes de M1): nucleo de compresion y extraccion.
- Especificado, pero no completo: `assembler.rewrite_history` (proxy generico
  Fase 2, fuera de alcance), `store`/telemetry (cache persistente entre
  reinicios, no hace falta con el cache del frontend).

## Componentes

| Modulo | Rol |
|---|---|
| `src/cotcompress/compression/` | Estrategias `full_cot`, `structured`, `summary`, `caveman`, `answer_only`, `discard` + `custom_strategy.py` (ejecucion de codigo del usuario, M3). |
| `src/cotcompress/extraction/` | Separacion de `<think>...</think>` y respuesta visible (texto completo, no incremental). |
| `src/cotcompress/serving/` | Backends de serving modulares para el chat (Ollama / MLX / fake), seleccionados por `COTCOMPRESS_BACKEND`. |
| `src/cotcompress/assembler/` | `assemble_chat_messages` (historial role-preserving del demo) + ensamblador experimental legado + `identify_conversation`/`rewrite_history`. |
| `src/cotcompress/api/` | `POST /api/chat` (streaming NDJSON), `POST /api/compress` (postproceso del turno), `/internal/llm_call` (loopback custom) y `/healthz`. |
| `src/cotcompress/store/` | Estado por conversacion — sin implementar; M2 cachea en el frontend en su lugar. |
| `frontend/` | Chat en React + Vite + TypeScript: sidebar de estrategias + editor de codigo custom, mensajes, bloque de razonamiento con pestañas Original/comprimido, streaming. |

## Como probar el nucleo (sin modelo)

```bash
python -m pip install -e .
python -m pytest tests/ -q
```

## Como correr el chat (Milestone 1)

Necesitas dos procesos: el backend (FastAPI) y el frontend (Vite). El backend
elige el modelo local segun `COTCOMPRESS_BACKEND`.

### Opcion A — MLX (Mac / Apple Silicon)

```bash
python -m pip install -e ".[dev]"   # incluye mlx-lm en macOS
# opcional: otro modelo/tamaño vía COTCOMPRESS_MLX_MODEL (default mlx-community/Qwen3.5-4B-4bit)
uvicorn cotcompress.api.server:app --port 8010
```

### Opcion B — Ollama (Windows / Mac / Linux)

```bash
# instalar Ollama (https://ollama.com/download) y levantarlo: `ollama serve`
ollama pull qwen3.5:4b
COTCOMPRESS_BACKEND=ollama uvicorn cotcompress.api.server:app --port 8010
# OLLAMA_HOST y COTCOMPRESS_MODEL son configurables si hace falta
```

### Frontend (cualquiera de las dos opciones)

```bash
cd frontend
npm install
npm run dev   # sirve en :5173, con proxy de /api hacia :8010
```

Abrir `http://localhost:5173`. El primer mensaje puede tardar mientras el
backend carga el modelo (o Ollama lo hace on-demand).

Durante una respuesta se puede cambiar la estrategia del sidebar. Cuando la
generacion termina, la app comprime el razonamiento con la ultima estrategia
seleccionada, muestra `Comprimiendo...` y mantiene deshabilitado el siguiente
envio hasta que la memoria quede lista. La estrategia elegida persiste al
refrescar la pagina; la conversacion no.

La opcion custom empieza con un ejemplo que traduce el razonamiento:

```python
def compress(reasoning: str) -> str:
    # llm_call agrega automaticamente el razonamiento actual.
    return llm_call("Traducí a inglés")
```

Arriba del editor hay plantillas agrupadas por motor. Las locales no cargan el
modelo: codigo Morse, muestreo pseudoaleatorio reproducible del 50% de las
palabras y una palabra de cada tres. Las plantillas con LLM incluyen ingles,
memoria util para turnos futuros, cancion de barrabrava, haiku y un resumen de
hasta 140 palabras. Al editar una plantilla pasa a `Personalizada`; el ultimo
codigo propio se conserva al alternar entre presets. El sandbox expone
`morse_encode(reasoning)` y `sample_words(reasoning, ratio, seed)` ademas de
`llm_call(instruction)`.

Durante `Comprimiendo...` el textarea queda habilitado para preparar el mensaje
siguiente, pero el boton y Enter no envian hasta que termine el postproceso.

## Documentos relacionados

- [`ARCHITECTURE.md`](ARCHITECTURE.md): decisiones de arquitectura del proxy.
- [`ROADMAP.md`](ROADMAP.md): fases pendientes del producto.
- [`../RUNBOOK.md`](../RUNBOOK.md): guia operativa paso a paso para levantar todo.

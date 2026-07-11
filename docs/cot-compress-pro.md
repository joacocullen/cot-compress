# CoT-Compress Pro

CoT-Compress Pro es la consola local de investigación de la rama
`feat/ingenieril-v2`. Conserva el Playground de la demo básica, pero agrega un
control plane persistente para diseñar, ejecutar, monitorear y comparar
experimentos sobre MTR-Bench, ToolSandbox, τ²-bench y Terminal-Bench.

La versión básica queda congelada en `feat/ingenieril`, commit `3388b48`. La
Pro usa un solo `llama-server`, un solo slot y una sola llamada al modelo a la
vez. Cerrar o refrescar el navegador no cancela una corrida.

## Arranque rápido de producto

Desde la raíz del repo:

```bash
python3.12 -m venv .venv-pro
source .venv-pro/bin/activate
python -m pip install -U pip
python -m pip install -e "cot-compress-system[dev]" -e "cot-memory-science[dev]"

cd cot-compress-system/frontend
npm ci
npm run build

cd ..
PYTHONPATH=src \
  COTCOMPRESS_SELF_URL=http://127.0.0.1:8010 \
  uvicorn cotcompress.api.server:app --host 127.0.0.1 --port 8010
```

Abrir `http://127.0.0.1:8010/experiments`. FastAPI sirve el build de React y
resuelve directamente rutas profundas como `/runs/<id>/results`.

Para desarrollar frontend y backend por separado:

```bash
# terminal 1, desde cot-compress-system/
PYTHONPATH=src uvicorn cotcompress.api.server:app --host 127.0.0.1 --port 8010

# terminal 2, desde cot-compress-system/frontend/
npm run dev
```

`VITE_API_PROXY=http://127.0.0.1:8011 npm run dev` permite apuntar Vite a otro
puerto sin editar archivos.

## Preparar una corrida real

La gestión es híbrida a propósito: la consola administra modelo, checkouts,
entornos y `llama-server`; Homebrew y Docker siguen siendo decisiones visibles
del investigador.

1. Instalar una vez el servidor:

   ```bash
   brew install llama.cpp
   ```

2. Para Terminal-Bench, abrir Docker Desktop y comprobar:

   ```bash
   docker info
   ```

3. Entrar a `/setup`. La pantalla muestra cada blocker con su evidencia.
4. Elegir el perfil en la UI y descargarlo, o indicar un GGUF existente que
   coincida exactamente con uno de los perfiles fijados:

   | Perfil | Arquitectura | Quant | Tamaño | Uso recomendado |
   |---|---|---:|---:|---|
   | Qwen3.6-35B-A3B | MoE, ~3B activos | UD-Q3_K_XL | 16.845.511.648 bytes | referencia local rápida |
   | Qwen3.5-27B Claude/Opus Distilled | denso, 27B activos | Q4_K_M | 16.540.267.968 bytes | evaluar calidad potencial; más lento |

   El 27B queda fijado al repositorio
   `Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-GGUF`, revisión
   `1d55f2c176098b40d36222078d84d5cd77bad13f`, archivo
   `Qwen3.5-27B.Q4_K_M.gguf` y SHA-256
   `050c89b0ff28bd17f60a204bb4b4035fda04717dcdb9271ebb71dad0e822fc82`.
   El 35B conserva la revisión y digest históricos.

   Cada descarga usa `.partial`, reanuda por HTTP Range, verifica tamaño y
   hash, y recién entonces renombra atómicamente el archivo. Cambiar de perfil
   exige detener primero el runtime; nunca se cargan dos modelos a la vez.

   Cada perfil fija también el chat template que entra al prompt. El 35B usa un
   snapshot del template embebido con un único parche tri-state para que
   `preserve_thinking=false` quite reasoning incluso dentro de una cadena de
   tools (SHA-256 `36c9923d...7550dc6`). El 27B suma ese control y el cierre
   explícito de thinking cuando `enable_thinking=false` (SHA-256
   `ac17c4ee...c9cf73c`), y usa `reasoning_format=deepseek` para recibir
   `reasoning_content` separado. Digests, parches y formato quedan congelados en
   el manifest.

5. Preparar desde la UI los benchmarks seleccionados. Cada uno queda en un
   checkout detached del commit fijado y con un entorno Python 3.12 propio.
6. Iniciar el runtime. El comando administrado usa Metal completo, contexto
   65.536, un slot, Flash Attention, KV `q8_0`, cache RAM de 2 GiB, Jinja,
   formato de reasoning fijado por perfil, métricas y slots.

Un servidor externo en `127.0.0.1:8080` solo se adopta si `/props`,
`/v1/models`, `/slots` y `/apply-template` demuestran modelo, contexto, slot y
template compatibles y la ruta reportada permite verificar el GGUF. Un simple
`/health` o un alias coincidente no alcanza. La consola no intenta matar un
proceso externo: hay que detenerlo desde la terminal que lo inició.

El modelo elegido, su cuantización, revisión y SHA del GGUF quedan congelados
en el manifest. Dos corridas con perfiles distintos pueden verse lado a lado,
pero la consola deshabilita conclusiones pareadas y marca el modelo como
confusor.

## Flujo de investigación

- `/playground`: prueba interactiva de estrategias; durante una corrida se
  puede escribir, pero Enviar queda bloqueado por el lease global.
- `/experiments`: drafts, historial y constructor de la matriz.
- `/runs/<id>/monitor`: progreso, eventos SSE reanudables, matriz provisional y
  controles de pausa/cancelación.
- `/runs/<id>/results`: gate científico, resultados por benchmark, deltas
  pareados, costos, cache, latencia y celdas trazables; al terminar permite
  descargar un snapshot JSON completo.
- `/runs/<id>/traces`: turnos, reasoning, memoria transformada, herramientas y
  tokens.
- `/runs/<id>/report`: vista previa, descarga del HTML standalone, Markdown y
  bundle ZIP reproducible. Las exportaciones finales se habilitan solamente en
  estados terminales. El ZIP materializa siempre los mismos artifacts, ignora
  symlinks y agrega `bundle_manifest.json` con tamaño y SHA-256 de cada archivo.
- `/compare`: deltas pareados solo cuando modelo, quant, backend, protocolo,
  commits, tareas y user-sim coinciden; si no, muestra los confusores.

El botón de lanzamiento congela `benchmark × task_id × strategy × seed` en un
manifest. Los cortes `Completo` y `Muestra N` enumeran primero el checkout
fijado dentro del entorno aislado; la muestra registra su seed. Editar el draft
después no altera esa corrida. Mientras una corrida reserva el modelo, la API y
la pantalla Entorno bloquean iniciar, detener o cambiar el runtime. El broker
vuelve a comprobar el perfil congelado antes de cada llamada para evitar mezclar
modelos dentro de una misma corrida.

## Semántica de memoria

El protocolo es `message_history_v3`:

- siempre conserva `system`, `user` y el estado técnico/tool requerido;
- `full_cot` reintegra la respuesta visible y el reasoning completo;
- `structured`, `summary`, `caveman` y `custom:*` reintegran la respuesta y el
  reasoning transformado;
- `answer_only` conserva historial visible sin reasoning y es el baseline;
- `discard` es una ablación estricta, no seleccionada por defecto;
- `preserve_thinking` histórico se normaliza a `full_cot`.

Las corridas reales usan `reasoning_content` nativo. Antes de inferir,
`/apply-template` comprueba que el reasoning aparezca donde corresponde y que
no aparezca en `answer_only`. Si el template falla, la celda se bloquea; no hay
fallback silencioso con etiquetas inventadas.

Cada custom guarda nombre, código, preset, parámetros, origen y SHA-256. Antes
de lanzar se compila y ejecuta en un subproceso descartable sobre un fixture;
`llm_call` se reemplaza allí por un stub determinístico para validar sin gastar
una generación. En la corrida real, `llm_call` recibe solo instrucción y
reasoning, nunca la respuesta final. Un timeout o error invalida la celda.

## Validez y métricas

El headline incluye únicamente celdas `ok`, fidelity verde, evidencia oficial
y grupos pareados completos. Los errores y `null` siguen visibles y nunca se
convierten en cero.

- los scores oficiales quedan separados por benchmark;
- el IC pareado bootstrap remuestrea `task_id`; los seeds son repeticiones;
- McNemar exacto usa el primer seed preregistrado;
- seeds adicionales se muestran como sensibilidad;
- cache hit es `Σcache_n / Σ(cache_n + prompt_n)`;
- TTFT queda `null` cuando no fue observado, sin sustituirlo por prefill;
- τ² registra por separado agente, compresor, user-sim y su eventual juez
  `NL_ASSERTION`, todos serializados sobre el mismo Qwen;
- no aparece costo monetario hasta configurar en el experimento tarifas por
  millón de tokens de entrada/salida; ese perfil queda congelado en el manifest.

Una corrida fake prueba producto, persistencia y contratos, pero siempre lleva
el gate `Solo diagnóstico` y no entra como evidencia científica.

## Persistencia y seguridad local

El estado del control plane vive en SQLite WAL administrado por SQLAlchemy 2,
con transacciones `BEGIN IMMEDIATE`, migraciones incrementales por versión de
schema y recovery. Los artefactos portables se escriben en
`cot-memory-science/results/pro/<run_id>/`; checkouts, entornos, locks, base y
GGUF viven en `.runtime/`, fuera de git.

Los resultados por celda se escriben primero a temporal y se renombran
atómicamente. Al reiniciar FastAPI, una celda incompleta vuelve a cola y una
celda atómica terminada se adopta sin duplicarla.

Guardas predeterminadas:

- 24 GiB disponibles antes de cargar el modelo;
- 8 GiB antes de Terminal-Bench y 5 GiB antes de los demás;
- por debajo de 3 GiB durante tres muestras consecutivas se cancela la llamada,
  se pausa por seguridad y se descarga el modelo;
- el lock de PID/puerto impide dos `llama-server`.

Los 24 GiB son un gate de **carga**, no un requisito posterior permanente: con
el runtime activo, Entorno evalúa el margen por celda (5 GiB; Terminal vuelve a
exigir 8 GiB en su preflight). Así macOS puede ocupar RAM con el modelo sin que
la consola lo marque falsamente como incapaz de ejecutar.

No hay autenticación: esta iteración escucha únicamente en `127.0.0.1` y es
single-user.

## Verificación

```bash
# backend/producto
cd cot-compress-system
PYTHONPATH=src python -m pytest tests -q
python -m ruff check src tests

# ciencia
cd ../cot-memory-science
PYTHONPATH=src:../cot-compress-system/src python -m pytest tests -q
python -m ruff check src tests

# frontend
cd ../cot-compress-system/frontend
npm test
npm run lint
npm run build
npm run test:e2e

# repo
cd ../..
git diff --check
```

Los smokes reales requieren que `/setup` esté completamente verde. El gate de
producto no debe confundirse con el gate científico: que una pantalla o un
worker fake funcione no demuestra que el benchmark oficial haya corrido.

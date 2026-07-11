# RUNBOOK — CoT-Compress v2 "Pro"

Guía operativa para levantar el sistema de cero. Todo corre local.

Esta rama tiene dos niveles de uso:

1. **Demo básica** (igual que `main`): chat con memoria de razonamiento
   comprimida. Secciones 1–7 de este runbook. No hace falta GPU dedicada (un
   modelo 4B cuantizado corre en CPU/Apple Silicon).
2. **Consola Pro**: experimentos y benchmarks reproducibles sobre `llama.cpp`
   con modelos ~16 GB. Sección 8 (arranque rápido) y el runbook completo en
   [`docs/cot-compress-pro.md`](docs/cot-compress-pro.md).

## 1. Requisitos

- Python 3.10+
- Node.js 20+ (para el frontend; el toolchain de Vite/rolldown necesita
  `util.styleText`, ausente en Node ≤ 18.19)
- Un backend de modelo, según tu máquina:
  - **Mac Apple Silicon** → MLX (se instala como dependencia opcional).
  - **Linux / Windows / Mac** → [Ollama](https://ollama.com/download).

## 2. Instalar y validar el núcleo (sin modelo)

```bash
git clone <este-repo>
cd cot-compress
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e "cot-compress-system[dev]" -e "cot-memory-science[dev]"
python -m pytest cot-compress-system/tests/ -q
```

Los tests usan el backend fake: si pasan, el núcleo de compresión, extracción,
ensamblado de historial y la API están sanos.

## 3. Levantar el backend

El backend se elige con la variable `COTCOMPRESS_BACKEND` (default: `mlx`).

### Opción A — MLX (Mac Apple Silicon)

```bash
python -m pip install "mlx-lm>=0.19"
cd cot-compress-system
uvicorn cotcompress.api.server:app --port 8010
```

Modelo default: `mlx-community/Qwen3.5-4B-4bit` (se descarga solo la primera
vez). Se puede cambiar con `COTCOMPRESS_MLX_MODEL`.

### Opción B — Ollama (Linux / Windows / Mac)

```bash
# en una terminal aparte (si no corre ya como servicio):
ollama serve
ollama pull qwen3.5:4b

cd cot-compress-system
COTCOMPRESS_BACKEND=ollama uvicorn cotcompress.api.server:app --port 8010
```

Configurables: `COTCOMPRESS_MODEL` (default `qwen3.5:4b`) y `OLLAMA_HOST`
(default `http://localhost:11434`).

### Verificar

```bash
curl http://127.0.0.1:8010/healthz
```

## 4. Levantar el frontend

En otra terminal:

```bash
cd cot-compress-system/frontend
npm install
npm run dev
```

Abrir <http://localhost:5173>. Vite proxya `/api` hacia el backend en `:8010`.

## 5. Uso

1. Escribir un mensaje. El primer turno puede tardar mientras se carga el
   modelo (o Ollama lo levanta on-demand).
2. El razonamiento (`<think>...</think>`) se muestra en vivo en un bloque
   colapsable.
3. En el sidebar se elige la **estrategia de memoria**. Al terminar cada
   respuesta la app muestra `Comprimiendo...`, comprime el razonamiento con la
   estrategia activa y recién entonces habilita el próximo envío. El bloque de
   razonamiento gana pestañas "Original" / comprimido con el delta de tokens.
4. La estrategia **custom** abre un editor de código: escribir
   `compress(reasoning: str) -> str`. Hay plantillas locales (código Morse,
   muestreo de palabras) y con LLM (`llm_call(instruction)`), por ejemplo:

   ```python
   def compress(reasoning: str) -> str:
       return llm_call("Traducí a inglés")
   ```

## 6. Variables de entorno (resumen)

| Variable | Default | Qué controla |
|---|---|---|
| `COTCOMPRESS_BACKEND` | `mlx` | Backend de serving: `mlx`, `ollama`, `fake`. |
| `COTCOMPRESS_MLX_MODEL` | `mlx-community/Qwen3.5-4B-4bit` | Modelo MLX. |
| `COTCOMPRESS_MODEL` | `qwen3.5:4b` | Modelo Ollama. |
| `OLLAMA_HOST` | `http://localhost:11434` | Dónde vive Ollama. |
| `COTCOMPRESS_SELF_URL` | `http://127.0.0.1:8010` | URL propia, usada por el loopback de `llm_call`. |
| `COTCOMPRESS_CUSTOM_TIMEOUT` | `60` | Timeout (s) del código custom sin LLM. |
| `COTCOMPRESS_CUSTOM_LLM_TIMEOUT` | `180` | Timeout (s) si el código usa `llm_call`. |

## 7. Troubleshooting

- **El primer mensaje tarda mucho.** Es la carga del modelo (MLX descarga
  ~2.5 GB la primera vez; Ollama carga on-demand). Los turnos siguientes son
  rápidos.
- **`Backend de serving desconocido`.** `COTCOMPRESS_BACKEND` solo acepta
  `mlx`, `ollama` o `fake`.
- **El frontend no conecta.** Verificar que el backend esté en `:8010`
  (`curl http://127.0.0.1:8010/healthz`) — el proxy de Vite apunta ahí.
- **La estrategia custom se corta.** El código corre en un subproceso con
  timeout; subir `COTCOMPRESS_CUSTOM_TIMEOUT` / `COTCOMPRESS_CUSTOM_LLM_TIMEOUT`
  si un modelo local lento lo necesita.
- **Probar sin ningún modelo.** `COTCOMPRESS_BACKEND=fake` levanta el server
  con respuestas sintéticas: sirve para ver el flujo de la UI y desarrollar.

## 8. Consola Pro (arranque rápido)

Requisitos extra: Python 3.12, `uv`, `llama.cpp` (`llama-server` en el PATH;
en Mac `brew install llama.cpp`), ~17 GB de disco por modelo GGUF, y Docker
solo si se corre Terminal-Bench.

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

FastAPI sirve el build de React: abrir <http://127.0.0.1:8010/setup> para
descargar/verificar el modelo, preparar los benchmarks e iniciar el runtime, y
<http://127.0.0.1:8010/experiments> para construir y lanzar una corrida (hay
un modo fake de diagnóstico que no necesita modelo).

El detalle completo — perfiles de modelo fijados por SHA-256, chat templates,
preparación de cada benchmark, flujo `/experiments → /runs → /compare`,
persistencia y troubleshooting — está en
[`docs/cot-compress-pro.md`](docs/cot-compress-pro.md).

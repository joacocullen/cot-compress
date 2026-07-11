# Configs

Esta carpeta define que experimento se corre, con que benchmark, modelo,
condiciones y output default.

## Configs principales

| Config | Uso |
|---|---|
| `paper_math_smoke_local.yaml` | Smoke chico para `paper_math`, ideal antes de correr algo largo. |
| `mtr_smoke_local.yaml` | Smoke chico para MTR. Requiere fixture o upstream local. |
| `paper_math_mlx_local.yaml` | Sweep normal en Mac/MLX. Tiene path de modelo local. |
| `mtr_mlx_local.yaml` | Sweep normal MTR en Mac/MLX. |
| `preserve_thinking_paper_math_mlx_local.yaml` | Piloto binario PT vs no PT sobre paper_math. |
| `preserve_thinking_mtr_mlx_local.yaml` | Piloto binario PT vs no PT sobre MTR. |

## Configs legacy

Hay configs historicas con DeepSeek-R1-Distill-Qwen, Gemma u otros modelos. No
son la linea activa del proyecto. La linea activa es Qwen-only; ver
[`../../docs/models.md`](../../docs/models.md).

Antes de reutilizar una config legacy, migrarla explicitamente a Qwen o moverla
a una carpeta legacy en una limpieza posterior.

## Configs personales

No commitear paths personales de modelos. Para Mac/MLX:

```bash
cp configs/preserve_thinking_mtr_mlx_local.yaml configs/preserve_thinking_mtr_mlx_local.mine.yaml
```

Editar el `.mine.yaml`. Estos archivos estan ignorados por git.

Tambien se puede usar:

```text
configs/local/
```

para variantes personales.

## Backend

Los backends esperados hoy:

- `mlx`: carga modelo local con `mlx-lm`.
- `vllm`: consume un servidor OpenAI-compatible via `OPENAI_BASE_URL`.
- `auto`: macOS -> `mlx`, Linux -> `vllm`. Es opt-in, no cambia configs
  existentes.
- dry-run: se activa por CLI con `--dry-run`, no por config.

Tambien se puede forzar por entorno:

```bash
export COTMEM_BACKEND=vllm
```

En PowerShell:

```powershell
$env:COTMEM_BACKEND = "vllm"
```

En Windows, `auto` falla con un mensaje claro para corridas reales. `--dry-run`
sigue funcionando porque usa backend fake y no carga modelo.

La comparacion experimental actual no es "muchos modelos", sino:

- Qwen 3.6 con Preserve Thinking.
- Qwen 3.6 sin Preserve Thinking / historial visible.
- Qwen 3.5 como comparacion sin entrenamiento especifico para aprovechar CoT
  preservado.

## Regla para outputs

Aunque una config tenga `output.dir`, para pruebas nuevas conviene pasar `--out`
por CLI:

```bash
python experiments/run_primary.py --config configs/mtr_smoke_local.yaml --out results/mtr-mini-2026-06-25
```

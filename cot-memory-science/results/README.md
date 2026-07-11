# Results

Outputs locales de experimentos. No commitear resultados pesados ni outputs
intermedios salvo que el equipo decida curar un reporte chico.

## Archivos esperados

Normalmente cada corrida escribe:

- `results.jsonl`: una fila por task/condition/seed.
- `metrics.json`: metricas agregadas.
- figuras `.pdf` si corresponde y matplotlib esta disponible.

## Nombres recomendados

Usar nombres que digan benchmark, modelo, tipo de run y fecha:

```text
paper-math-qwen36-preserve-mini-2026-06-25
mtr-qwen36-preserve-nightly-2026-06-25
mtr-qwen36-strategies-mini-2026-06-25
```

## Reanudacion

Los runners saltean entradas ya presentes en `results.jsonl`. Eso permite
reanudar, pero tambien puede ocultar que estas mirando resultados viejos.

Para una prueba limpia, crear un directorio nuevo con `--out`.

## Que revisar antes de confiar

- `metrics.json` existe y corresponde al `results.jsonl` actual.
- El commit y config estan anotados en el mensaje del equipo o reporte.
- No hubo tasa alta de invalid actions en MTR.
- No hubo loops o timeouts masivos.
- Las condiciones comparadas tienen el mismo conjunto de tareas/seeds cuando la
  comparacion debe ser pareada.

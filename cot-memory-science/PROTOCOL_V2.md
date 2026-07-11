# Protocolo experimental v2

Este protocolo reemplaza el primer run del harness. Los resultados producidos
antes de `protocol_version: 2` se conservan solo como diagnostico y no deben
usarse como evidencia sobre la hipotesis.

## Unidad experimental

La unidad pareada es `(task_id, dependency_level, seed, trace_hash)`.

1. Se genera una unica traza del turno inicial para cada tarea y seed.
2. Se valida la respuesta inicial, la presencia de CoT y las etiquetas requeridas.
3. Las seis condiciones reciben exactamente esa misma traza.
4. Los turnos posteriores pueden divergir como consecuencia de la memoria usada.

El archivo `base_traces.jsonl` es el manifest auditable. Una traza invalida se
registra con `invalid_reasons` y se excluye de todas las condiciones por igual.
`trace_summary.json` resume la tasa de aceptacion y los motivos de exclusion.

## Condiciones

| Condicion | Memoria del turno previo |
|---|---|
| `full_cot` | CoT completo + respuesta |
| `structured` | JSON comprimido + respuesta |
| `summary` | resumen con presupuesto efectivo + respuesta |
| `caveman` | borrador con presupuesto efectivo + respuesta |
| `answer_only` | solo respuesta |
| `discard` | nada |

Las preguntas de turnos anteriores no se reinyectan. Esto sigue la formula del
paper `Prompt_(N+1) + c(CoT_N) + answer_N` e impide resolver otra vez GSM8K desde
el enunciado original cuando la condicion elimina el razonamiento.

## Grading

- La respuesta del turno inicial se compara contra la solucion gold.
- Los follow-ups dependientes se comparan contra los valores `[Rj]` observados en
  la traza congelada.
- Cada log guarda `reference_answer` y `grading_basis`.
- Una etiqueta faltante invalida la traza; nunca se reemplaza silenciosamente por
  el paso `[Rj]` de la solucion gold.

Esto separa correccion del problema original de consistencia/reutilizacion de la
memoria producida por el modelo.

## Reproducibilidad

- El seed se envia al endpoint de vLLM.
- Generacion y compresion usan seeds deterministas separados.
- Cada resultado guarda `trace_hash` y `protocol_version`.
- La reanudacion ignora resultados v1 aunque compartan task, seed y condicion.

## Manipulation check

El check de borrado se reporta en `manipulation_checks.jsonl` pero no filtra el
dataset principal. Las variantes intacta y ablacionada comparten la misma traza.
Una seleccion futura por regimen requiere un piloto separado y un manifest
congelado antes del run principal.

## Metricas y costo

`metrics.json` incluye:

- accuracy final e IC bootstrap agrupado por tarea;
- accuracy de todos los turnos dependientes;
- utilidad futura;
- ratio efectivo de tokens persistidos sobre CoT crudo;
- diferencia pareada contra `answer_only` con numero de pares;
- costo total de prompts, completions y llamadas del compresor.

Cuando vLLM devuelve `usage`, se usan esos conteos. El fallback es el tokenizer
local del mismo modelo.

## Gates antes del run principal

1. Tests offline completos.
2. Piloto de 20 a 50 tareas.
3. Extraccion de CoT y etiquetas >= 95%.
4. Cero pares con hashes de traza diferentes entre condiciones.
5. `answer_only` y `discard` con contextos distintos.
6. Fallbacks de compresion reportados y por debajo del umbral acordado.
7. Caida por ablacion reportada sobre el piloto, sin seleccionar por outcome.

Solo despues de estos gates corresponde correr Qwen3.6-27B y replicar con un
modelo comparable, por ejemplo Qwen3.5-27B.

El piloto versionado esta en `configs/pilot_v2.yaml` y se ejecuta con:

```bash
python experiments/run_primary.py --config configs/pilot_v2.yaml --out results/pilot_v2
```

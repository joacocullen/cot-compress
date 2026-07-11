# Data

Esta carpeta mezcla fixtures chicos versionados con datos grandes/locales que no
se commitean.

## Versionado en git

Se versionan solo datos chicos necesarios para tests y smoke runs:

- `lost_in_conversation/math_gsm8k_shards.jsonl`
- `lost_in_conversation/manifest.json`
- `mtr_bench/fixture/mtr_fixture.jsonl`
- `mtr_bench/manifest.json`

## No versionado

No se versiona:

- checkouts completos de benchmarks
- caches de Hugging Face
- datasets grandes
- outputs de corridas

Para MTR real, el upstream local esperado es:

```text
data/mtr_bench/upstream_local/
```

Ese path esta ignorado por git.

## Descargar MTR

```bash
cd cot-memory-science
export PYTHONPATH=src:../cot-compress-system/src
python scripts/setup/download_mtr_bench.py
```

Si no esta descargado, los dry-runs que usan fixture pueden seguir sirviendo,
pero una corrida MTR real no.

Nota: `scripts/check_local_readiness.py --no-model` chequea MTR real. Si falla
por `data/mtr_bench/upstream_local`, descargar MTR o correr un smoke de
`paper_math` mientras tanto.

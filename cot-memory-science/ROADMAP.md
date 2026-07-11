# Roadmap — cot-memory-science

Dos entregas: **survey** (temprana) y **paper ACL** (final).

## Fase 0 — Esqueleto + diseño (hecho)
- [x] Estructura del paquete; re-export del núcleo compartido.
- [x] Corte primario preregistrado (`configs/primary.yaml`).
- [x] Pregunta, hipótesis (H1–H3), métricas y complicaciones en el README.

## Fase 1 — Survey (entrega temprana)
- [ ] Estado del arte: CoT intra-turno (chain-of-draft, TokenSkip, CoT-Valve,
      Coconut), memoria entre turnos (Self-Notes, Reflexion, MemGPT),
      degradación multiturno (Laban 2025), curse-of-thoughts (Zheng/Li 2025).
- [ ] Posicionar el gap: utilidad futura ≠ fidelidad intra-turno.

## Fase 2 — Infraestructura experimental (hecho — código listo, falta correr en GPU)
- [x] Servir modelo open-weight (vLLM) offline en el job + cliente HTTP stdlib
      (`serving/`, `slurm/`, `scripts/setup/`); extracción de CoT crudo validada.
- [x] `tasks/sharding.py`: tareas multiturno con dependencia del RAZONAMIENTO
      graduada (etiquetas `[Rj]` + consulta de intermedios), verificada por
      `manipulation_check`.
- [x] `runner/multiturn.py`: pipeline completo (Fig. 1) con logging de tokens.
- [x] `structured`/`summary`/`caveman` + fuentes `self`/`external`/`rule` en el
      núcleo compartido. Barrido reanudable en `sweep.py`. 16 tests offline en verde.

## Fase 3 — Corte primario (resultados del paper) — corrió, falta interpretar
- [x] Correr las 5 condiciones + baseline × dependencia × seeds. **Job `33571` (7B@c6,
      TP=2): 2100 corridas** → `metrics.json` + figuras en `/share/data3/jcullen/results/primary_7b/`.
- [x] Métricas implementadas: desempeño, utilidad futura (N+k), Pareto, bootstrap CI.
- [x] Figuras implementadas: U invertida (H1), Pareto, supervivencia de error.
- [x] H2 (inversión de ranking) y H3 (tipos de dependencia vía StructFlowBench) cableados.
- [ ] **Interpretar `metrics.json`**: ¿aparece la U en el corte high/medium? Réplica 14B.
      (Detalle de ejecución y cómo reproducir/reanudar: [`../README.md`](../README.md) §9.)

## Fase 4 — Análisis y escritura del paper ACL
- [ ] Descomposición del CoT por componentes (qué conviene persistir).
- [ ] Limitaciones, amenazas a la validez.
- [ ] Redacción final en formato ACL.

## Fase 5 — Opcionales (v2) — scaffolded e implementados
- [x] Manipulation check de la dependencia (`tasks/dependency.py`).
- [x] Fuente `rule` (no-LLM) → separar filtrado de regeneración.
- [x] Test de mecanismo (`mechanism/`) → evidencia causal del filtrado.
- [x] MTR-Bench (interactivo, reemplaza τ-bench) + StructFlowBench (H3) +
      seqBench (sonda de ruido). Réplica 14B en c4.
      Nota: adaptadores de DATOS reales de MTR-Bench/StructFlowBench requieren
      clonar/cachear los repos en el login node (ver `scripts/setup/cache_datasets.py`).

## Riesgos → mitigaciones (resumen)
- CoT no expuesto → pesos abiertos (no negociable).
- U no aparece → reencuadre como frente costo–desempeño + mecanismo.
- Filtrado vs. regeneración → fuente `rule`.
- Dependencia no real → manipulation check.
- Varianza alta / costo → seeds + CIs + corte primario chico + caché.

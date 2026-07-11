# Roadmap — CoT-Compress (ingeniería)

Fases incrementales; cada una deja algo demostrable.

**Nota (Milestones 1, 2 y 3):** M3 agregó una 7ma estrategia — "custom" —, no
prevista en ninguna Fase de este roadmap: el usuario escribe su propia función
de compresión en Python desde el sidebar, ejecutada en un subproceso con
timeout/kill real y un `llm_call` que hace loopback a `POST /internal/llm_call`.
Es la pieza final del plan de milestones del usuario, no una fase nueva del
roadmap original.

**Nota (Milestones 1 y 2):** el desarrollo real sigue los milestones del
usuario, no este orden de fases tal cual. M1 construyó un chat propio
(`frontend/` + `POST /api/chat`, ver README) en vez del proxy OpenAI-compatible
genérico de la Fase 2 — no hay LiteLLM ni Modo A/B, porque no hacen falta para
un chat propio de un solo usuario. M2 agregó la elección de estrategia +
compresión real (adelantando parte de Fase 3: "toggle de política", "memory
inspector" vía las pestañas Original/comprimido en la UI) pero **sin** el
mecanismo genérico de Fase 2: `assembler.rewrite_history` sigue sin
implementar a propósito (asume reescribir mensajes `assistant` en un array
OpenAI-style; M2 usa `assemble_chat_messages` en su lugar, que reconstruye la
conversación preservando roles y liga la memoria comprimida al `assistant`
histórico correspondiente). Tampoco hay `store`/telemetry — el cache de
compresiones por estrategia vive en el frontend, no en el servidor.

## Fase 0 — Esqueleto (hecho)
- [x] Estructura de paquete, núcleo compartido `compression` + `extraction`.
- [x] Tests de humo del núcleo (sin modelo).
- [x] Especificación: README + ARCHITECTURE.

## Fase 1 — Núcleo funcional in-process (hecho)
- [x] Implementar `structured` / `summary` / `caveman` con un LLM (vLLM local).
      Hecho en `compression/strategies.py` (validado por la ciencia, que lo re-exporta).
- [x] Implementar fuente `rule` (truncado + extracción por reglas, sin LLM).
- [x] Reparación de JSON malformado + fallback (`_coerce_json` + modo `_fallback`).
- [~] `extraction` para reasoning tokens: maneja `<think>…</think>` (R1-distill/Qwen);
      falta cubrir formatos opacos de otros proveedores (degrada a `answer_only`).

## Fase 2 — Proxy end-to-end (Modo A transparente)
- [ ] `api/server.py`: `/v1/chat/completions` con LiteLLM.
- [ ] `assembler.rewrite_history`: reescritura del CoT del historial.
- [ ] `telemetry`: tokens / costo / latencia / ahorro por turno.
- [ ] `store` SQLite + caché de compresión por hash.

## Fase 3 — UI / demo
- [ ] Chat + memory inspector (estado `c(·)` por turno).
- [ ] Contadores en vivo + ahorro acumulado.
- [ ] Toggle de política en caliente.

## Fase 4 — Robustez y deployment
- [ ] Evicción de memoria; modo stateful (header / Responses API).
- [ ] Streaming con buffering del CoT.
- [ ] `docker compose up` reproducible + endpoint público para la demo.

## Fase 5 — Cierre del loop con la ciencia
- [ ] Fijar `DEFAULT_POLICY` con la mejor condición del paper.
- [ ] Modo "experimento vía HTTP" para correr el harness contra el proxy real.

## Riesgos → mitigaciones
- CoT oculto por upstream → priorizar vLLM open-weight; degradar a `answer_only`.
- Overhead de compresión > ahorro → umbral por longitud/turnos.
- Estado en API stateless → Modo A por defecto (ver ARCHITECTURE.md).
- Streaming vs. compresión → bufferear turno previo, streamear el actual.

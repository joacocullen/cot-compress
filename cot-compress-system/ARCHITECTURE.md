# Arquitectura de CoT-Compress

## Flujo por request

```
1. Cliente → POST /v1/chat/completions  { messages: [...historial completo...] }
2. assembler.identify_conversation(body) → conv_id
3. assembler.rewrite_history(messages, conv_id, policy):
      por cada turno previo del historial:
        extraction.extract(assistant_msg) → (cot, answer)
        compression.compress(cot) → c(cot)     # según policy
        reemplazar el CoT verboso por c(cot), dejar answer intacta
4. LiteLLM → modelo upstream (vLLM / OpenAI / ...)
5. extraction.extract(respuesta) → (cot_N, a_N)
6. store.append(conv_id, compression.compress(cot_N))   # cachea para el próximo turno
7. telemetry.record(...)  →  devolver respuesta al cliente
```

## El problema del estado (decisión central)

La API de chat/completions de OpenAI es **stateless**: el cliente reenvía el
historial completo en cada request y **no** manda un identificador de
conversación. Pero nuestro valor es justamente mantener estado comprimido por
conversación. Hay dos modos, y soportamos ambos:

### Modo A — Transparente (default, sin cooperación del cliente)

No necesitamos id propio: el historial ya viene en `messages`. El proxy
**reescribe ese historial** reemplazando cada CoT verboso de turnos anteriores
por su versión comprimida antes de forwardear. Es el verdadero "drop-in".

- ✅ Funciona con cualquier cliente OpenAI sin cambios.
- ✅ No hay que reconciliar estado: la fuente de verdad es lo que manda el cliente.
- ⚠️ Requiere que el CoT de turnos previos venga en el historial (cliente que lo
  conserva). Si el cliente ya lo tiró, no hay nada que comprimir (pero tampoco
  hay problema de costo).
- ⚠️ Recomprime en cada request (mitigable con caché por hash del CoT).

### Modo B — Stateful (store propio)

El proxy guarda el estado comprimido y el cliente manda solo el turno nuevo.
Identificación de conversación, en orden de preferencia:

1. Header explícito `X-Conversation-Id` (si el cliente coopera).
2. `previous_response_id` de la **Responses API** de OpenAI (estado server-side
   nativo) si se usa ese endpoint.
3. Hash del primer mensaje de usuario (heurística estable; ver `assembler.py`).

- ✅ Cliente manda menos tokens; control total de la memoria y la evicción.
- ⚠️ Hay que reconciliar con lo que el cliente sí reenvíe (riesgo de duplicar o
  desincronizar el contexto).

**Default: Modo A** por ser el más robusto y verdaderamente drop-in. El Modo B
se habilita con header/Responses API.

## Núcleo compartido con la ciencia

`compression/` y `extraction/` son **canónicos acá** y los consume
`../cot-memory-science/`:

```
cot-compress-system/                      cot-memory-science/
  src/cotcompress/                          src/cotmem/
    compression/  ◄──────── importa ───────── compression/  (re-exporta)
    extraction/   ◄──────── importa ───────── extraction/   (re-exporta)
```

La ciencia hace `pip install -e ../cot-compress-system` y reusa exactamente las
mismas estrategias `c(·)`. Así el "óptimo" experimental y el "default" del
producto son literalmente el mismo objeto.

## Dos formas de correr experimentos sobre el sistema

1. **In-process** (rápido, para barridos grandes): la ciencia importa
   `compression`/`extraction` directo, sin levantar el servidor.
2. **Vía HTTP** (valida el sistema real, end-to-end): la ciencia apunta su
   cliente OpenAI al proxy y mide lo que un usuario real mediría.

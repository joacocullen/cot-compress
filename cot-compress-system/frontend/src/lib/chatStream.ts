import type { ChatDoneEvent, ChatMessage, Strategy, StreamEvent } from '../types'

class ChatStreamError extends Error {}

async function responseError(response: Response): Promise<string> {
  const raw = await response.text().catch(() => '')
  try {
    const payload = JSON.parse(raw) as { detail?: string | { message?: string } }
    if (typeof payload.detail === 'string') return payload.detail
    if (payload.detail?.message) return payload.detail.message
  } catch {
    // El backend puede devolver texto plano; se usa abajo sin perderlo.
  }
  return raw
}

/**
 * POSTea el historial (con thinking + compresiones ya cacheadas) a /api/chat
 * bajo la estrategia activa, y va llamando `onEvent` a medida que llegan
 * líneas NDJSON — no espera a la respuesta completa.
 */
export async function streamChat(
  messages: ChatMessage[],
  strategy: Strategy,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
  customCode?: string,
): Promise<ChatDoneEvent> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      strategy,
      custom_code: strategy === 'custom' ? customCode : undefined,
      messages: messages.map(({ role, content, thinking, compressions }) => ({
        role,
        content,
        thinking,
        compressions,
      })),
    }),
    signal,
  })

  if (!response.ok || !response.body) {
    const detail = await responseError(response)
    throw new Error(`El chat falló (${response.status}). ${detail}`.trim())
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let doneEvent: ChatDoneEvent | null = null

  function emit(line: string) {
    const event = JSON.parse(line) as StreamEvent
    if (event.type === 'error') {
      void reader.cancel()
      throw new ChatStreamError(event.message || 'El modelo local interrumpió la generación.')
    }
    if (event.type === 'done') doneEvent = event
    onEvent(event)
  }

  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        if (line.trim()) emit(line)
      }
    }
    if (buffer.trim()) emit(buffer)
  } catch (error) {
    if (error instanceof ChatStreamError) throw error
    throw new Error('Se interrumpió la conexión con el modelo local. Revisá Entorno y volvé a intentar.')
  }

  if (!doneEvent) throw new Error('El chat terminó sin enviar el evento final.')
  return doneEvent
}

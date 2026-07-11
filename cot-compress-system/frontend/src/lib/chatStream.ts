import type { ChatDoneEvent, ChatMessage, Strategy, StreamEvent } from '../types'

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
    const detail = await response.text().catch(() => '')
    throw new Error(`El chat falló (${response.status}). ${detail}`.trim())
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let doneEvent: ChatDoneEvent | null = null

  function emit(line: string) {
    const event = JSON.parse(line) as StreamEvent
    if (event.type === 'done') doneEvent = event
    onEvent(event)
  }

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

  if (!doneEvent) throw new Error('El chat terminó sin enviar el evento final.')
  return doneEvent
}

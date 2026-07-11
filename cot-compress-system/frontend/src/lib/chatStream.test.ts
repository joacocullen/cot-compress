import { http, HttpResponse } from 'msw'
import { describe, expect, it, vi } from 'vitest'
import { worker } from '../test/worker'
import { streamChat } from './chatStream'

describe('streamChat', () => {
  it('expone el mensaje accionable de un preflight 503', async () => {
    worker.use(http.post('/api/chat', () => HttpResponse.json({
      detail: {
        code: 'model_runtime_unavailable',
        message: 'llama-server no está disponible. Iniciá el runtime desde Entorno antes de enviar.',
      },
    }, { status: 503 })))

    await expect(streamChat(
      [{ role: 'user', content: 'hola' }],
      'full_cot',
      vi.fn(),
    )).rejects.toThrow(
      'El chat falló (503). llama-server no está disponible. Iniciá el runtime desde Entorno antes de enviar.',
    )
  })

  it('preserva los deltas y propaga el error NDJSON sin fingir un done', async () => {
    worker.use(http.post('/api/chat', () => new HttpResponse([
      JSON.stringify({ type: 'content', delta: 'respuesta parcial' }),
      JSON.stringify({
        type: 'error',
        code: 'model_stream_interrupted',
        message: 'El modelo local dejó de responder.',
        retryable: true,
        partial: true,
      }),
      '',
    ].join('\n'), {
      headers: { 'Content-Type': 'application/x-ndjson' },
    })))
    const onEvent = vi.fn()

    await expect(streamChat(
      [{ role: 'user', content: 'hola' }],
      'full_cot',
      onEvent,
    )).rejects.toThrow('El modelo local dejó de responder.')
    expect(onEvent).toHaveBeenCalledTimes(1)
    expect(onEvent).toHaveBeenCalledWith({ type: 'content', delta: 'respuesta parcial' })
  })
})

import type { CompressionResult, Strategy } from '../types'

export async function compressTurn(
  strategy: Strategy,
  thinking: string,
  content: string,
  customCode?: string,
  signal?: AbortSignal,
): Promise<CompressionResult> {
  const response = await fetch('/api/compress', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      strategy,
      thinking,
      content,
      custom_code: strategy === 'custom' ? customCode : undefined,
    }),
    signal,
  })

  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`La compresión falló (${response.status}). ${detail}`.trim())
  }

  return (await response.json()) as CompressionResult
}

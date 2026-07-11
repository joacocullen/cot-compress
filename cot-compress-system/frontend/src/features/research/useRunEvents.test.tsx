import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useRunEvents } from './useRunEvents'

class FakeEventSource {
  static current: FakeEventSource | null = null
  onopen: (() => void) | null = null
  onerror: (() => void) | null = null
  onmessage: ((event: MessageEvent<string>) => void) | null = null
  close = vi.fn()
  listeners = new Map<string, EventListener>()

  constructor(_url: string) {
    FakeEventSource.current = this
  }

  addEventListener(type: string, listener: EventListener) {
    this.listeners.set(type, listener)
  }

  removeEventListener(type: string) {
    this.listeners.delete(type)
  }
}

function Harness({ terminal = false }: { terminal?: boolean }) {
  const { connection } = useRunEvents('run-1', true, terminal)
  return <span>{connection}</span>
}

function renderHarness(terminal = false) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><Harness terminal={terminal} /></QueryClientProvider>)
}

describe('useRunEvents', () => {
  beforeEach(() => {
    vi.stubGlobal('EventSource', FakeEventSource as unknown as typeof EventSource)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    FakeEventSource.current = null
  })

  it('expone live, reconnecting y polling sin perder la vista', async () => {
    renderHarness()
    await waitFor(() => expect(FakeEventSource.current).not.toBeNull())
    act(() => FakeEventSource.current?.onopen?.())
    expect(screen.getByText('live')).toBeVisible()
    act(() => FakeEventSource.current?.onerror?.())
    expect(screen.getByText('reconnecting')).toBeVisible()
    act(() => { FakeEventSource.current?.onerror?.(); FakeEventSource.current?.onerror?.() })
    expect(screen.getByText('polling')).toBeVisible()
  })

  it('cierra el stream al terminar una corrida en vez de reconectar en loop', async () => {
    renderHarness(true)
    await waitFor(() => expect(FakeEventSource.current).not.toBeNull())
    act(() => FakeEventSource.current?.onerror?.())
    expect(screen.getByText('closed')).toBeVisible()
    expect(FakeEventSource.current?.close).toHaveBeenCalled()
  })
})

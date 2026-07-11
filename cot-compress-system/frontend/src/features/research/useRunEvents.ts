import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { runEventWireSchema } from './schemas'
import { researchEventUrl } from './api'
import { researchKeys } from './queryKeys'
import type { RunEvent } from './types'

export type EventConnection = 'connecting' | 'live' | 'reconnecting' | 'polling' | 'closed'

const EVENT_TYPES = [
  'run_created', 'run_state', 'cell_started', 'turn_completed', 'metric_snapshot',
  'model_call_completed', 'resource_snapshot', 'cell_completed', 'warning', 'artifact_ready', 'heartbeat',
] as const

const MAX_VISIBLE_EVENTS = 300

export function useRunEvents(runId: string, enabled = true, terminal = false) {
  const queryClient = useQueryClient()
  const [events, setEvents] = useState<RunEvent[]>([])
  const [connection, setConnection] = useState<EventConnection>('connecting')
  const failuresRef = useRef(0)

  useEffect(() => {
    if (!enabled) {
      setConnection('closed')
      return
    }

    let disposed = false
    const source = new EventSource(researchEventUrl(runId))
    setConnection('connecting')

    const receive = (message: MessageEvent<string>) => {
      let decoded: unknown
      try {
        decoded = JSON.parse(message.data) as unknown
      } catch {
        return
      }
      const parsed = runEventWireSchema.safeParse(decoded)
      if (!parsed.success || disposed) return
      const wire = parsed.data
      const type = wire.type === 'run_created' ? 'run_state' : wire.type
      if (!EVENT_TYPES.includes(wire.type as (typeof EVENT_TYPES)[number])) return
      const event: RunEvent = {
        id: wire.id,
        type: type as RunEvent['type'],
        timestamp: wire.timestamp,
        message: typeof wire.payload.message === 'string' ? wire.payload.message : null,
        payload: { ...wire.payload, cell_id: wire.cell_id },
      }
      setEvents((current) => {
        if (current.some((item) => item.id === event.id)) return current
        return [...current, event].slice(-MAX_VISIBLE_EVENTS)
      })
      failuresRef.current = 0
      setConnection('live')

      if (['run_state', 'cell_completed', 'artifact_ready'].includes(event.type)) {
        void queryClient.invalidateQueries({ queryKey: researchKeys.run(runId) })
      }
      if (['cell_completed', 'metric_snapshot'].includes(event.type)) {
        void queryClient.invalidateQueries({ queryKey: researchKeys.metrics(runId) })
      }
      if (event.type === 'cell_completed') {
        void queryClient.invalidateQueries({ queryKey: [...researchKeys.run(runId), 'results'] })
      }
    }

    const handlers = EVENT_TYPES.map((type) => {
      const handler = (event: Event) => receive(event as MessageEvent<string>)
      source.addEventListener(type, handler)
      return [type, handler] as const
    })
    source.onmessage = receive
    source.onopen = () => {
      failuresRef.current = 0
      setConnection('live')
    }
    source.onerror = () => {
      if (terminal) {
        source.close()
        setConnection('closed')
        return
      }
      failuresRef.current += 1
      setConnection(failuresRef.current >= 3 ? 'polling' : 'reconnecting')
    }

    return () => {
      disposed = true
      handlers.forEach(([type, handler]) => source.removeEventListener(type, handler))
      source.close()
    }
  }, [enabled, queryClient, runId, terminal])

  return { events, connection }
}

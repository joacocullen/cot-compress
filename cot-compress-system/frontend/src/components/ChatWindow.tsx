import { useLayoutEffect, useRef } from 'react'
import type { UIEvent, WheelEvent } from 'react'
import type { AppPhase, ChatMessage, Strategy } from '../types'
import { MessageBubble } from './MessageBubble'

const NEAR_BOTTOM_PX = 96

interface ChatWindowProps {
  messages: ChatMessage[]
  activeIndex: number | null
  activeStrategy: Strategy
  phase: AppPhase
}

export function ChatWindow({ messages, activeIndex, activeStrategy, phase }: ChatWindowProps) {
  const windowRef = useRef<HTMLDivElement>(null)
  const shouldFollowRef = useRef(true)
  const previousMessageCountRef = useRef(0)
  const scrollFrameRef = useRef<number | null>(null)

  function cancelScheduledScroll() {
    if (scrollFrameRef.current === null) return
    cancelAnimationFrame(scrollFrameRef.current)
    scrollFrameRef.current = null
  }

  function isNearBottom(element: HTMLDivElement) {
    return element.scrollHeight - element.scrollTop - element.clientHeight <= NEAR_BOTTOM_PX
  }

  function handleScroll(event: UIEvent<HTMLDivElement>) {
    const shouldFollow = isNearBottom(event.currentTarget)
    shouldFollowRef.current = shouldFollow
    if (!shouldFollow) cancelScheduledScroll()
  }

  function handleWheel(event: WheelEvent<HTMLDivElement>) {
    // Cortamos el seguimiento apenas empieza un gesto hacia arriba, antes de
    // que el siguiente token alcance a programar otro scroll al fondo.
    if (event.deltaY < 0) {
      shouldFollowRef.current = false
      cancelScheduledScroll()
    }
  }

  useLayoutEffect(() => {
    const element = windowRef.current
    const newMessageWasAdded = messages.length > previousMessageCountRef.current
    previousMessageCountRef.current = messages.length

    // Al enviar un turno nuevo sí queremos llevar al usuario a la respuesta.
    // Durante el streaming, en cambio, sólo seguimos si no subió a leer.
    if (newMessageWasAdded) shouldFollowRef.current = true
    if (!element || !shouldFollowRef.current) return

    cancelScheduledScroll()
    scrollFrameRef.current = requestAnimationFrame(() => {
      element.scrollTop = element.scrollHeight
      scrollFrameRef.current = null
    })

    return cancelScheduledScroll
  }, [messages, phase])

  if (messages.length === 0) {
    return (
      <div className="chat-window chat-window-empty">
        <p>Escribí algo para empezar. Vas a ver el razonamiento del modelo en vivo.</p>
      </div>
    )
  }

  return (
    <div
      ref={windowRef}
      className="chat-window"
      onScroll={handleScroll}
      onWheel={handleWheel}
    >
      {messages.map((message, i) => (
        <MessageBubble
          key={i}
          message={message}
          phase={i === activeIndex ? phase : 'idle'}
          activeStrategy={activeStrategy}
        />
      ))}
    </div>
  )
}

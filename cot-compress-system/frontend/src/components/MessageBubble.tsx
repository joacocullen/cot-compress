import type { AppPhase, ChatMessage, Strategy } from '../types'
import { ThinkingBlock } from './ThinkingBlock'

interface MessageBubbleProps {
  message: ChatMessage
  phase: AppPhase
  activeStrategy: Strategy
}

export function MessageBubble({ message, phase, activeStrategy }: MessageBubbleProps) {
  return (
    <article className="message">
      <p className="message-role">{message.role === 'user' ? 'Usuario' : 'Asistente'}</p>
      {message.role === 'assistant' && (
        <ThinkingBlock
          thinking={message.thinking ?? ''}
          phase={phase}
          compressions={message.compressions}
          activeStrategy={activeStrategy}
        />
      )}
      <p className="message-content">
        {message.content}
        {phase === 'generating' && !message.content && (
          <span className="typing-cursor" aria-hidden="true" />
        )}
      </p>
    </article>
  )
}

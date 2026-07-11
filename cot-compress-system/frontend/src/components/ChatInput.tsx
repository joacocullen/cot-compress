import { useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'

interface ChatInputProps {
  inputDisabled: boolean
  sendDisabled: boolean
  phase: 'idle' | 'generating' | 'compressing'
  onSend: (text: string) => void
}

export function ChatInput({ inputDisabled, sendDisabled, phase, onSend }: ChatInputProps) {
  const [value, setValue] = useState('')

  function submit() {
    const text = value.trim()
    if (!text || sendDisabled) return
    onSend(text)
    setValue('')
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault()
    submit()
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      if (sendDisabled) return
      e.preventDefault()
      submit()
    }
  }

  return (
    <form className="chat-input" onSubmit={handleSubmit}>
      <textarea
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={
          phase === 'compressing'
            ? 'Prepará el próximo mensaje… se habilita al terminar la compresión'
            : 'Escribí un mensaje… (Enter para enviar, Shift+Enter para saltar de línea)'
        }
        disabled={inputDisabled}
        rows={2}
      />
      <button type="submit" disabled={sendDisabled || !value.trim()}>
        {phase === 'idle' ? 'Enviar' : phase === 'generating' ? 'Generando…' : 'Comprimiendo…'}
      </button>
    </form>
  )
}

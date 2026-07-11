import { STRATEGIES } from '../types'
import type { Strategy } from '../types'
import { rememberCustomDraft } from '../customPresets'
import { CodeEditor } from './CodeEditor'
import { CustomPresetPicker } from './CustomPresetPicker'

interface SidebarProps {
  strategy: Strategy
  onChange: (strategy: Strategy) => void
  customCode: string
  onCustomCodeChange: (code: string) => void
}

export function Sidebar({ strategy, onChange, customCode, onCustomCodeChange }: SidebarProps) {
  const isCustom = strategy === 'custom'

  function handleCustomCodeChange(code: string) {
    rememberCustomDraft(code)
    onCustomCodeChange(code)
  }

  return (
    <aside className="sidebar" data-expanded={isCustom}>
      <p className="sidebar-title">Estrategia</p>
      <ul className="strategy-list">
        {STRATEGIES.map((s) => (
          <li key={s.id}>
            <label className="strategy-option" data-active={s.id === strategy}>
              <input
                type="radio"
                name="strategy"
                value={s.id}
                checked={s.id === strategy}
                onChange={() => onChange(s.id)}
              />
              <span className="strategy-label">{s.label}</span>
              <span className="strategy-description">{s.description}</span>
            </label>
            {s.id === 'custom' && isCustom && (
              <div className="custom-editor">
                <CustomPresetPicker code={customCode} onChange={onCustomCodeChange} />
                <CodeEditor value={customCode} onChange={handleCustomCodeChange} />
                <p className="custom-editor-hint">
                  Definí <code>compress(reasoning: str) -&gt; str</code>. Podés llamar a{' '}
                  <code>llm_call(instruction)</code>: el razonamiento actual se agrega
                  automáticamente. Helpers locales: <code>morse_encode</code> y{' '}
                  <code>sample_words</code>.
                </p>
              </div>
            )}
          </li>
        ))}
      </ul>
    </aside>
  )
}

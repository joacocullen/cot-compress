import {
  CUSTOM_PRESETS,
  CUSTOM_STARTER_CODE,
  CUSTOM_DRAFT_STORAGE_KEY,
  findCustomPreset,
} from '../customPresets'

interface CustomPresetPickerProps {
  code: string
  onChange: (code: string) => void
}

export function CustomPresetPicker({ code, onChange }: CustomPresetPickerProps) {
  const activePreset = findCustomPreset(code)
  const selectedValue = activePreset?.id ?? 'custom'
  const localPresets = CUSTOM_PRESETS.filter((preset) => preset.engine === 'local')
  const llmPresets = CUSTOM_PRESETS.filter((preset) => preset.engine === 'llm')

  function selectPreset(id: string) {
    if (!activePreset && code.trim()) {
      localStorage.setItem(CUSTOM_DRAFT_STORAGE_KEY, code)
    }
    if (id === 'custom') {
      onChange(localStorage.getItem(CUSTOM_DRAFT_STORAGE_KEY) ?? CUSTOM_STARTER_CODE)
      return
    }
    const preset = CUSTOM_PRESETS.find((candidate) => candidate.id === id)
    if (preset) onChange(preset.code)
  }

  const metadata = activePreset ?? {
    description: 'Código editado por vos. Se guarda automáticamente en este navegador.',
    engine: 'local' as const,
    kind: 'Transformación' as const,
    recommended: false,
  }

  return (
    <div className="custom-preset-picker">
      <div className="custom-preset-heading">
        <label htmlFor="custom-preset">Plantilla custom</label>
        {activePreset?.recommended && <span className="custom-preset-recommended">Sugerida</span>}
      </div>
      <select
        id="custom-preset"
        className="custom-preset-select"
        value={selectedValue}
        onChange={(event) => selectPreset(event.target.value)}
      >
        <option value="custom">Personalizada</option>
        <optgroup label="Sin modelo · instantáneas">
          {localPresets.map((preset) => (
            <option key={preset.id} value={preset.id}>
              {preset.label}
            </option>
          ))}
        </optgroup>
        <optgroup label="Con modelo · semánticas">
          {llmPresets.map((preset) => (
            <option key={preset.id} value={preset.id}>
              {preset.label}
            </option>
          ))}
        </optgroup>
      </select>
      <div className="custom-preset-meta" aria-live="polite">
        <div className="custom-preset-badges">
          <span className="custom-preset-badge" data-engine={metadata.engine}>
            {metadata.engine === 'llm' ? 'LLM' : 'Local'}
          </span>
          <span className="custom-preset-badge">{metadata.kind}</span>
        </div>
        <p>{metadata.description}</p>
      </div>
    </div>
  )
}

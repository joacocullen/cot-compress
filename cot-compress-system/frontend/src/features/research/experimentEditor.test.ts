import { describe, expect, it } from 'vitest'
import { countExperimentCells, defaultExperiment, experimentReducer } from './experimentEditor'
import type { CatalogResponse } from './types'

const catalog: CatalogResponse = {
  protocol_version: 'message_history_v3',
  model_profile: {
    id: 'qwen', label: 'Qwen', repository: '', filename: '', revision: 'main', sha256: '',
    expected_size_bytes: 0, context_size: 65536, slots: 1, quantization: '', quality_note: '', speed_note: '',
  },
  model_profiles: [{
    id: 'qwen', label: 'Qwen', repository: '', filename: '', revision: 'main', sha256: '',
    expected_size_bytes: 0, context_size: 65536, slots: 1, quantization: '', quality_note: '', speed_note: '',
  }],
  default_model_profile_id: 'qwen',
  benchmarks: [
    { id: 'mtr', label: 'MTR', description: '', ready: true, requirements: [], presets: [{ id: 'smoke', label: 'Smoke', task_ids: ['a'] }] },
    { id: 'tau2', label: 'Tau2', description: '', ready: true, requirements: [], presets: [{ id: 'smoke', label: 'Smoke', task_ids: ['7', '8'] }] },
  ],
  strategies: [
    { id: 'answer_only', label: 'Answer only', description: '', kind: 'canonical', default_selected: true },
    { id: 'full_cot', label: 'Full CoT', description: '', kind: 'canonical', default_selected: true },
    { id: 'summary', label: 'Summary', description: '', kind: 'canonical' },
  ],
}

describe('experiment editor', () => {
  it('expande tareas por estrategia y seed sin tratar seeds como tareas', () => {
    const draft = { ...defaultExperiment(catalog), seeds: [11, 29] }
    expect(countExperimentCells(draft, catalog)).toBe(12)
  })

  it('mueve el baseline si se deselecciona el baseline actual', () => {
    const draft = defaultExperiment(catalog)
    const next = experimentReducer(draft, {
      type: 'toggle-strategy',
      strategy: { id: 'answer_only', label: 'Answer only', kind: 'canonical' },
    })
    expect(next.baseline).toBe('full_cot')
    expect(next.strategies.map((item) => item.id)).toEqual(['full_cot'])
  })

  it('mantiene varias custom con identidad independiente', () => {
    const draft = defaultExperiment(catalog)
    const first = experimentReducer(draft, {
      type: 'add-custom',
      strategy: { id: 'custom:a', label: 'A', kind: 'custom', code: 'return reasoning' },
    })
    const second = experimentReducer(first, {
      type: 'add-custom',
      strategy: { id: 'custom:b', label: 'B', kind: 'custom', code: 'return reasoning[:20]' },
    })
    expect(second.strategies.filter((item) => item.kind === 'custom')).toHaveLength(2)
  })

  it('congela N y seed al elegir una muestra dinámica', () => {
    const draft = defaultExperiment(catalog)
    const sampled = experimentReducer(
      experimentReducer(draft, {
        type: 'benchmark-preset', benchmarkId: 'mtr', preset: 'sample', taskIds: [],
      }),
      { type: 'benchmark-option', benchmarkId: 'mtr', field: 'sample_seed', value: 77 },
    )
    expect(sampled.benchmarks[0]).toMatchObject({ preset: 'sample', n_tasks: 10, sample_seed: 77 })
  })
})

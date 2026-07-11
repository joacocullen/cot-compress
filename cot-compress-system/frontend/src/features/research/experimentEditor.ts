import type {
  BenchmarkSelection,
  CatalogResponse,
  ExperimentDraft,
  StrategySelection,
} from './types'

export type ExperimentAction =
  | { type: 'replace'; draft: ExperimentDraft }
  | { type: 'field'; field: 'name' | 'hypothesis' | 'notes' | 'baseline'; value: string }
  | { type: 'seeds'; seeds: number[] }
  | { type: 'toggle-benchmark'; benchmark: BenchmarkSelection }
  | { type: 'benchmark-preset'; benchmarkId: string; preset: string; taskIds: string[] }
  | { type: 'benchmark-option'; benchmarkId: string; field: 'n_tasks' | 'sample_seed'; value: number }
  | { type: 'toggle-strategy'; strategy: StrategySelection }
  | { type: 'add-custom'; strategy: StrategySelection }
  | { type: 'update-custom'; id: string; field: 'label' | 'code' | 'timeout_seconds'; value: string | number }
  | { type: 'remove-custom'; id: string }
  | { type: 'generation'; field: keyof ExperimentDraft['generation']; value: number }
  | { type: 'pricing'; field: 'input_per_million' | 'output_per_million'; value: number | null }
  | { type: 'execution-mode'; value: 'fake' | 'real' }

export function experimentReducer(state: ExperimentDraft, action: ExperimentAction): ExperimentDraft {
  switch (action.type) {
    case 'replace':
      return action.draft
    case 'field':
      return { ...state, [action.field]: action.value }
    case 'seeds':
      return { ...state, seeds: action.seeds }
    case 'toggle-benchmark': {
      const selected = state.benchmarks.some((item) => item.id === action.benchmark.id)
      return {
        ...state,
        benchmarks: selected
          ? state.benchmarks.filter((item) => item.id !== action.benchmark.id)
          : [...state.benchmarks, action.benchmark],
      }
    }
    case 'benchmark-preset':
      return {
        ...state,
        benchmarks: state.benchmarks.map((item) => item.id === action.benchmarkId
          ? {
              ...item,
              preset: action.preset,
              task_ids: action.taskIds,
              n_tasks: action.preset === 'sample' ? (item.n_tasks ?? 10) : null,
            }
          : item),
      }
    case 'benchmark-option':
      return {
        ...state,
        benchmarks: state.benchmarks.map((item) => item.id === action.benchmarkId
          ? { ...item, [action.field]: action.value }
          : item),
      }
    case 'toggle-strategy': {
      const selected = state.strategies.some((item) => item.id === action.strategy.id)
      const strategies = selected
        ? state.strategies.filter((item) => item.id !== action.strategy.id)
        : [...state.strategies, action.strategy]
      const baseline = strategies.some((item) => item.id === state.baseline)
        ? state.baseline
        : strategies.find((item) => item.id === 'answer_only')?.id ?? strategies[0]?.id ?? ''
      return { ...state, strategies, baseline }
    }
    case 'add-custom':
      return { ...state, strategies: [...state.strategies, action.strategy] }
    case 'update-custom':
      return {
        ...state,
        strategies: state.strategies.map((item) => item.id === action.id
          ? { ...item, [action.field]: action.value }
          : item),
      }
    case 'remove-custom':
      return {
        ...state,
        strategies: state.strategies.filter((item) => item.id !== action.id),
        baseline: state.baseline === action.id ? 'answer_only' : state.baseline,
      }
    case 'generation':
      return { ...state, generation: { ...state.generation, [action.field]: action.value } }
    case 'pricing': {
      const current = state.pricing ?? {
        label: 'Perfil configurable',
        currency: 'USD' as const,
        input_per_million: 0,
        output_per_million: 0,
      }
      const next = { ...current, [action.field]: action.value ?? 0 }
      return {
        ...state,
        pricing: next.input_per_million > 0 || next.output_per_million > 0
          ? next
          : undefined,
      }
    }
    case 'execution-mode':
      return { ...state, execution_mode: action.value }
  }
}

export function defaultExperiment(catalog: CatalogResponse): ExperimentDraft {
  const benchmarks = catalog.benchmarks.map((benchmark) => {
    const preset = benchmark.presets.find((item) => item.id === 'smoke') ?? benchmark.presets[0]
    return {
      id: benchmark.id,
      preset: preset?.id ?? 'smoke',
      task_ids: preset?.task_ids ?? [],
      sample_seed: 42,
    }
  })
  const canonical = catalog.strategies.filter((strategy) => strategy.kind === 'canonical')
  const selected = canonical.filter((strategy) => strategy.default_selected || ['answer_only', 'full_cot'].includes(strategy.id))
  return {
    name: 'Piloto comparativo',
    hypothesis: '',
    notes: '',
    baseline: selected.some((item) => item.id === 'answer_only') ? 'answer_only' : selected[0]?.id ?? '',
    seeds: [42],
    benchmarks,
    strategies: selected.map((strategy) => ({
      id: strategy.id,
      label: strategy.label,
      kind: 'canonical',
      params: {},
    })),
    generation: {
      temperature: 0,
      max_tokens: 4096,
      max_turns: 16,
      context_size: 65536,
    },
    execution_mode: 'real',
    protocol: 'message_history_v3',
  }
}

export function countExperimentCells(draft: ExperimentDraft, catalog: CatalogResponse) {
  const tasks = draft.benchmarks.reduce((sum, selected) => {
    if (selected.task_ids.length > 0) return sum + selected.task_ids.length
    if (selected.n_tasks) return sum + selected.n_tasks
    const benchmark = catalog.benchmarks.find((item) => item.id === selected.id)
    const preset = benchmark?.presets.find((item) => item.id === selected.preset)
    return sum + (preset?.task_ids.length ?? preset?.count ?? 0)
  }, 0)
  return tasks * draft.strategies.length * draft.seeds.length
}

export type RunState =
  | 'queued'
  | 'preflight'
  | 'running'
  | 'pause_requested'
  | 'paused'
  | 'finalizing'
  | 'completed'
  | 'completed_with_errors'
  | 'cancelling'
  | 'cancelled'
  | 'failed'

export type RuntimeStatus = 'stopped' | 'starting' | 'ready' | 'busy' | 'stopping' | 'error'

export interface TaskPreset {
  id: string
  label: string
  description?: string
  task_ids: string[]
  count?: number | null
}

export interface BenchmarkCatalogItem {
  id: string
  label: string
  description: string
  ready: boolean
  task_count?: number | null
  presets: TaskPreset[]
  requirements: string[]
}

export interface StrategyCatalogItem {
  id: string
  label: string
  description: string
  kind: 'canonical' | 'custom'
  uses_llm?: boolean
  default_selected?: boolean
}

export interface ModelProfile {
  id: string
  label: string
  repository: string
  filename: string
  revision: string
  sha256: string
  expected_size_bytes: number
  context_size: number
  slots: number
  quantization: string
  architecture?: 'dense' | 'moe'
  active_parameters_billions?: number | null
  quality_note: string
  speed_note: string
  recommended?: boolean
}

export interface CatalogResponse {
  protocol_version: string
  model_profile: ModelProfile
  model_profiles: ModelProfile[]
  default_model_profile_id: string
  benchmarks: BenchmarkCatalogItem[]
  strategies: StrategyCatalogItem[]
}

export interface ReadinessCheck {
  id: string
  label: string
  status: 'ready' | 'warning' | 'blocked' | 'checking'
  detail: string
  command?: string | null
}

export interface ReadinessResponse {
  ready: boolean
  checks: ReadinessCheck[]
  blockers: string[]
  warnings: string[]
  resources: {
    total_memory_gb?: number | null
    available_memory_gb?: number | null
    disk_free_gb?: number | null
    memory_pressure?: string | null
  }
  models: Array<{
    profile_id: string
    status: 'ready' | 'missing' | 'invalid'
    path?: string | null
    detail: string
  }>
}

export interface RuntimeResponse {
  status: RuntimeStatus
  managed: boolean
  model_id?: string | null
  gguf_path?: string | null
  pid?: number | null
  port?: number | null
  context_size?: number | null
  slots?: number | null
  busy_owner?: string | null
  message?: string | null
}

export interface BenchmarkSelection {
  id: string
  preset: string
  task_ids: string[]
  n_tasks?: number | null
  sample_seed?: number | null
}

export interface StrategySelection {
  id: string
  label: string
  kind: 'canonical' | 'custom'
  code?: string | null
  timeout_seconds?: number | null
  params?: Record<string, unknown>
}

export interface ExperimentDraft {
  id?: string
  name: string
  hypothesis: string
  notes: string
  baseline: string
  seeds: number[]
  benchmarks: BenchmarkSelection[]
  strategies: StrategySelection[]
  generation: {
    temperature: number
    max_tokens: number
    max_turns: number
    context_size: number
  }
  pricing?: {
    label: string
    currency: 'USD'
    input_per_million: number
    output_per_million: number
  }
  execution_mode: 'fake' | 'real'
  protocol: 'message_history_v3' | 'imported'
  created_at?: string | null
  updated_at?: string | null
}

export interface ExperimentValidation {
  valid: boolean
  blockers: string[]
  warnings: string[]
  total_cells: number
  estimated_seconds?: number | null
  estimated_disk_bytes?: number | null
  expanded_cells?: Array<{
    benchmark: string
    task_id: string
    strategy: string
    seed: number
  }>
}

export interface RunProgress {
  completed_cells: number
  total_cells: number
  failed_cells: number
  percent: number
  elapsed_seconds?: number | null
  eta_low_seconds?: number | null
  eta_high_seconds?: number | null
}

export interface RunCellRef {
  benchmark: string
  task_id: string
  strategy: string
  seed: number
  turn?: number | null
}

export interface RunSummary {
  id: string
  experiment_id: string
  name: string
  state: RunState
  created_at: string
  started_at?: string | null
  finished_at?: string | null
  progress: RunProgress
  current_cell?: RunCellRef | null
  warnings: string[]
  validity?: 'valid' | 'diagnostic' | 'pending'
}

export interface RunDetail extends RunSummary {
  manifest?: Record<string, unknown>
  pause_requested?: boolean
  failure_reason?: string | null
  experiment?: ExperimentDraft | null
}

export interface RunEvent {
  id: string
  type:
    | 'run_state'
    | 'cell_started'
    | 'turn_completed'
    | 'model_call_completed'
    | 'cell_completed'
    | 'metric_snapshot'
    | 'resource_snapshot'
    | 'warning'
    | 'log'
    | 'artifact_ready'
    | 'heartbeat'
  timestamp: string
  message?: string | null
  payload: Record<string, unknown>
}

export interface StrategyMetric {
  strategy_id: string
  label: string
  n: number
  success_rate?: number | null
  mean_score?: number | null
  ci_low?: number | null
  ci_high?: number | null
  total_tokens?: number | null
  prompt_tokens?: number | null
  completion_tokens?: number | null
  compression_tokens?: number | null
  latency_seconds?: number | null
  cache_hit_rate?: number | null
  monetary_cost?: number | null
  monetary_currency?: string | null
  error_rate?: number | null
}

export interface MetricsResponse {
  provisional: boolean
  gate: {
    status: 'valid' | 'diagnostic' | 'pending'
    label: string
    reasons: string[]
    paired_coverage?: number | null
  }
  strategy_summaries: StrategyMetric[]
  paired_deltas: Array<{
    benchmark: string
    strategy_id: string
    baseline_id: string
    n_pairs: number
    score_delta?: number | null
    success_delta?: number | null
    token_delta?: number | null
    latency_delta?: number | null
    ci_low?: number | null
    ci_high?: number | null
    p_value?: number | null
  }>
  benchmark_summaries: Array<{
    benchmark: string
    strategy_id: string
    n: number
    success_rate?: number | null
    mean_score?: number | null
    ci_low?: number | null
    ci_high?: number | null
  }>
}

export interface ResultCell {
  id: string
  benchmark: string
  task_id: string
  strategy: string
  seed: number
  status: 'queued' | 'running' | 'ok' | 'error' | 'truncated' | 'invalid'
  success?: boolean | null
  score?: number | null
  total_tokens?: number | null
  latency_seconds?: number | null
  cache_hit_rate?: number | null
  turns?: number | null
  error?: string | null
}

export interface ResultsResponse {
  cells: ResultCell[]
  total: number
  page: number
  page_size: number
}

export interface TraceTurn {
  turn: number
  role: string
  reasoning: string
  compressed_memory: string
  content: string
  tool_name?: string | null
  prompt_tokens?: number | null
  completion_tokens?: number | null
}

export interface TraceResponse {
  run_id: string
  benchmark: string
  task_id: string
  strategy: string
  seed: number
  turns: TraceTurn[]
}

export interface ReportResponse {
  status: 'pending' | 'ready' | 'failed'
  html_url?: string | null
  html_download_url?: string | null
  markdown_url?: string | null
  markdown_download_url?: string | null
  json_download_url?: string | null
  results_download_url?: string | null
  zip_url?: string | null
  narrative_status?: 'none' | 'pending' | 'ready' | 'failed'
  error?: string | null
}

export interface ComparisonResponse {
  compatible: boolean
  issues: string[]
  runs: RunSummary[]
  metrics: Array<MetricsResponse & { run_id: string }>
}

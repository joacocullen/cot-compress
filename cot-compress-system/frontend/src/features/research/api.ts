import { z } from 'zod'
import {
  catalogSchema,
  catalogWireSchema,
  compareWireSchema,
  experimentDraftSchema,
  experimentWireSchema,
  metricsWireSchema,
  readinessWireSchema,
  reportWireSchema,
  resultsWireSchema,
  runWireSchema,
  runtimeWireSchema,
  setupJobWireSchema,
  traceWireSchema,
  validationWireSchema,
} from './schemas'
import type {
  CatalogResponse,
  ComparisonResponse,
  ExperimentDraft,
  ExperimentValidation,
  MetricsResponse,
  ReadinessResponse,
  ReportResponse,
  ResultsResponse,
  RunDetail,
  RunState,
  RuntimeResponse,
  TraceResponse,
} from './types'

const BASE = '/api/research'

export class ApiError extends Error {
  status: number
  detail: string

  constructor(message: string, status: number, detail = '') {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function rawRequest<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      Accept: 'application/json',
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  })

  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new ApiError(`La API de investigación respondió ${response.status}.`, response.status, detail)
  }

  const value = response.status === 204 ? {} : await response.json()
  const parsed = schema.safeParse(value)
  if (!parsed.success) {
    throw new ApiError('La API devolvió datos incompatibles con el contrato frontend.', 502, parsed.error.message)
  }
  return parsed.data
}

async function action(path: string, body?: unknown, method = 'POST') {
  return rawRequest(path, z.record(z.string(), z.unknown()), {
    method,
    body: body === undefined ? undefined : JSON.stringify(body),
  })
}

const RUN_STATES = new Set<RunState>([
  'queued', 'preflight', 'running', 'pause_requested', 'paused', 'finalizing',
  'completed', 'completed_with_errors', 'cancelling', 'cancelled', 'failed',
])

function runState(value: string): RunState {
  return RUN_STATES.has(value as RunState) ? value as RunState : 'failed'
}

function asString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback
}

function asNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function asBoolean(value: unknown): boolean | null {
  return typeof value === 'boolean' ? value : null
}

function normalizeCatalog(wire: z.infer<typeof catalogWireSchema>): CatalogResponse {
  const profiles = wire.model_profiles?.length ? wire.model_profiles : [wire.model_profile]
  const defaultProfileId = wire.default_model_profile_id
    && profiles.some((profile) => profile.id === wire.default_model_profile_id)
    ? wire.default_model_profile_id
    : wire.model_profile.id
  const legacyProfile = profiles.find((profile) => profile.id === defaultProfileId) ?? wire.model_profile
  return catalogSchema.parse({
    protocol_version: wire.protocol_version,
    model_profile: legacyProfile,
    model_profiles: profiles,
    default_model_profile_id: defaultProfileId,
    benchmarks: wire.benchmarks.map((benchmark) => ({
      id: benchmark.id,
      label: benchmark.label,
      description: benchmark.description,
      ready: true,
      task_count: Math.max(...benchmark.presets.map((preset) => preset.task_ids.length), 0),
      requirements: [
        benchmark.commit ? `Commit ${benchmark.commit}` : '',
        benchmark.requires_docker ? 'Docker requerido' : '',
        benchmark.memory_min_gb ? `${benchmark.memory_min_gb} GB libres` : '',
      ].filter(Boolean),
      presets: benchmark.presets.map((preset) => ({
        id: preset.id,
        label: preset.label,
        task_ids: preset.task_ids,
        count: preset.task_ids.length,
      })),
    })),
    strategies: wire.strategies.map((strategy) => ({
      id: strategy.id,
      label: strategy.label,
      description: strategy.id === 'answer_only'
        ? 'Baseline: conserva la respuesta visible, sin razonamiento.'
        : strategy.id === 'discard'
          ? 'Ablación estricta de memoria natural del asistente.'
          : '',
      kind: strategy.kind === 'custom' ? 'custom' : 'canonical',
      default_selected: strategy.default_selected,
    })),
  })
}

function normalizeReadiness(wire: z.infer<typeof readinessWireSchema>): ReadinessResponse {
  return {
    ready: wire.ready_for_real,
    checks: wire.checks.map((check) => ({
      id: check.id,
      label: check.label,
      status: check.status === 'missing' ? 'blocked' : check.status,
      detail: check.detail,
      command: check.action ?? null,
    })),
    blockers: wire.blockers,
    warnings: wire.checks.filter((check) => check.status === 'warning').map((check) => check.detail),
    resources: {
      total_memory_gb: wire.memory.total_gb,
      available_memory_gb: wire.memory.available_gb,
      disk_free_gb: wire.disk.free_gb,
      memory_pressure: wire.memory.pressure_free_percent === null
        ? null
        : `${wire.memory.pressure_free_percent.toFixed(0)}% libre`,
    },
    models: wire.models,
  }
}

function normalizeRuntime(wire: z.infer<typeof runtimeWireSchema>): RuntimeResponse {
  const profile = wire.profile ?? {}
  return {
    status: wire.state === 'running' || wire.state === 'external'
      ? 'ready'
      : wire.state,
    managed: wire.managed,
    model_id: asString(profile.id) || null,
    gguf_path: wire.model_path,
    pid: wire.pid,
    port: wire.base_url ? Number(new URL(wire.base_url).port || 80) : null,
    context_size: asNumber(profile.context_tokens) ?? asNumber(profile.context_size),
    slots: asNumber(profile.slots),
    busy_owner: null,
    message: wire.error,
  }
}

function normalizeExperiment(wire: z.infer<typeof experimentWireSchema>): ExperimentDraft {
  const generation = wire.config.generation && typeof wire.config.generation === 'object'
    ? wire.config.generation as Record<string, unknown>
    : {}
  return experimentDraftSchema.parse({
    ...wire.config,
    strategies: Array.isArray(wire.config.strategies)
      ? wire.config.strategies.map((raw) => {
          const strategy = raw && typeof raw === 'object' ? raw as Record<string, unknown> : {}
          const id = asString(strategy.id)
          return { ...strategy, id, label: asString(strategy.label, id) }
        })
      : [],
    generation: {
      temperature: asNumber(generation.temperature) ?? 0,
      max_tokens: asNumber(generation.max_tokens) ?? 4096,
      max_turns: asNumber(generation.max_turns) ?? 16,
      context_size: asNumber(generation.context_size ?? generation.context_tokens) ?? 65536,
    },
    id: wire.id,
    name: asString(wire.config.name, wire.name),
    created_at: wire.created_at,
    updated_at: wire.updated_at,
  })
}

function normalizeRun(wire: z.infer<typeof runWireSchema>): RunDetail {
  const completed = wire.completed_cells
  const total = wire.total_cells
  const errorText = wire.error
    ? typeof wire.error === 'string' ? wire.error : JSON.stringify(wire.error)
    : null
  const current = wire.cells?.find((cell) => cell.id === wire.current_cell_id)
  return {
    id: wire.id,
    experiment_id: wire.experiment_id,
    name: `Corrida ${wire.id.slice(0, 8)}`,
    state: runState(wire.state),
    created_at: wire.created_at,
    started_at: wire.started_at,
    finished_at: wire.finished_at,
    progress: {
      completed_cells: completed,
      total_cells: total,
      failed_cells: wire.failed_cells,
      percent: Math.max(0, Math.min(100, wire.progress.fraction * 100)),
      elapsed_seconds: wire.progress.elapsed_seconds ?? (wire.started_at
        ? Math.max(0, (new Date(wire.finished_at ?? wire.updated_at).valueOf() - new Date(wire.started_at).valueOf()) / 1000)
        : null),
      eta_low_seconds: wire.progress.eta_low_seconds,
      eta_high_seconds: wire.progress.eta_high_seconds,
    },
    current_cell: current ? {
      benchmark: asString(current.benchmark),
      task_id: asString(current.task_id),
      strategy: asString(current.strategy_id),
      seed: asNumber(current.seed) ?? 0,
    } : null,
    warnings: errorText ? [errorText] : [],
    validity: ['completed', 'completed_with_errors'].includes(wire.state) ? 'pending' : 'pending',
    manifest: wire.manifest ?? undefined,
    pause_requested: wire.pause_requested,
    failure_reason: errorText,
  }
}

function normalizeValidation(wire: z.infer<typeof validationWireSchema>): ExperimentValidation {
  const cells = Object.entries(wire.expanded_tasks).flatMap(([benchmark, taskIds]) =>
    taskIds.map((taskId) => ({ benchmark, task_id: taskId, strategy: '', seed: 0 })),
  )
  return {
    valid: wire.valid,
    blockers: wire.issues.filter((issue) => issue.level === 'blocker').map((issue) => issue.message),
    warnings: wire.issues.filter((issue) => issue.level !== 'blocker').map((issue) => issue.message),
    total_cells: wire.total_cells,
    estimated_seconds: wire.estimated_seconds,
    estimated_disk_bytes: wire.estimated_disk_bytes,
    expanded_cells: cells,
  }
}

function normalizeMetrics(wire: z.infer<typeof metricsWireSchema>): MetricsResponse {
  const strategyMap = new Map<string, MetricsResponse['strategy_summaries'][number]>()
  const strategyBenchmarkCount = new Map<string, number>()
  const benchmarkSummaries: MetricsResponse['benchmark_summaries'] = []
  const pairedDeltas: MetricsResponse['paired_deltas'] = []

  for (const [benchmark, group] of Object.entries(wire.by_benchmark)) {
    for (const [strategyId, row] of Object.entries(group.by_strategy)) {
      benchmarkSummaries.push({
        benchmark,
        strategy_id: strategyId,
        n: row.n,
        success_rate: row.success_rate,
        mean_score: row.mean_score,
        ci_low: Array.isArray(row.score_ci95) ? asNumber(row.score_ci95[0]) : null,
        ci_high: Array.isArray(row.score_ci95) ? asNumber(row.score_ci95[1]) : null,
      })
      strategyBenchmarkCount.set(strategyId, (strategyBenchmarkCount.get(strategyId) ?? 0) + 1)
      const existing = strategyMap.get(strategyId)
      const weight = existing?.n ?? 0
      const nextN = weight + row.n
      const weighted = (before: number | null | undefined, next: number | null | undefined) => {
        if (next === null || next === undefined) return before ?? null
        if (!existing || weight === 0) return next
        if (before === null || before === undefined || nextN === 0) return next
        return ((before * weight) + (next * row.n)) / nextN
      }
      strategyMap.set(strategyId, {
        strategy_id: strategyId,
        label: strategyId,
        n: nextN,
        success_rate: weighted(existing?.success_rate, row.success_rate),
        mean_score: weighted(existing?.mean_score, row.mean_score),
        total_tokens: weighted(existing?.total_tokens, row.mean_total_tokens),
        prompt_tokens: weighted(existing?.prompt_tokens, row.mean_prompt_tokens),
        completion_tokens: weighted(existing?.completion_tokens, row.mean_completion_tokens),
        compression_tokens: weighted(existing?.compression_tokens, row.mean_compression_tokens),
        latency_seconds: weighted(existing?.latency_seconds, row.mean_latency_ms === null || row.mean_latency_ms === undefined ? null : row.mean_latency_ms / 1000),
        cache_hit_rate: weighted(existing?.cache_hit_rate, row.cache_hit_rate),
        monetary_cost: weighted(existing?.monetary_cost, row.mean_monetary_cost),
        monetary_currency: row.monetary_currency ?? existing?.monetary_currency ?? null,
        ci_low: existing?.ci_low ?? (Array.isArray(row.score_ci95) ? asNumber(row.score_ci95[0]) : null),
        ci_high: existing?.ci_high ?? (Array.isArray(row.score_ci95) ? asNumber(row.score_ci95[1]) : null),
      })
    }
    for (const [strategyId, rawDelta] of Object.entries(group.paired_vs_baseline)) {
      if (!rawDelta || typeof rawDelta !== 'object') continue
      const delta = rawDelta as Record<string, unknown>
      pairedDeltas.push({
        benchmark,
        strategy_id: strategyId,
        baseline_id: wire.baseline,
        n_pairs: asNumber(delta.n_pairs) ?? 0,
        score_delta: asNumber(delta.mean_score_delta ?? delta.score_delta),
        success_delta: asNumber(delta.mean_success_delta ?? delta.success_delta),
        token_delta: asNumber(delta.mean_total_token_delta ?? delta.token_delta),
        latency_delta: (() => { const value = asNumber(delta.mean_latency_delta_ms ?? delta.mean_latency_delta ?? delta.latency_delta); return value === null ? null : value / 1000 })(),
        ci_low: Array.isArray(delta.score_delta_ci95) ? asNumber(delta.score_delta_ci95[0]) : asNumber(delta.ci_low),
        ci_high: Array.isArray(delta.score_delta_ci95) ? asNumber(delta.score_delta_ci95[1]) : asNumber(delta.ci_high),
        p_value: delta.mcnemar && typeof delta.mcnemar === 'object'
          ? asNumber((delta.mcnemar as Record<string, unknown>).p_value)
          : asNumber(delta.p_value),
      })
    }
  }

  return {
    provisional: wire.provisional,
    gate: {
      status: wire.gate.status === 'interpretable' ? 'valid' : 'diagnostic',
      label: wire.gate.status === 'interpretable' ? 'Apto para interpretación' : 'Solo diagnóstico',
      reasons: wire.gate.reasons,
      paired_coverage: wire.n_total > 0 ? wire.n_ok / wire.n_total : null,
    },
    // Tokens, latencia, cache y success binario se pueden agregar sobre la
    // matriz completa. El score oficial no: cada benchmark puede usar una
    // escala distinta. Si hay más de uno, la vista consume los summaries por
    // benchmark y este campo queda deliberadamente vacío.
    strategy_summaries: [...strategyMap.values()].map((row) => (
      (strategyBenchmarkCount.get(row.strategy_id) ?? 0) > 1
        ? { ...row, mean_score: null, ci_low: null, ci_high: null }
        : row
    )),
    paired_deltas: pairedDeltas,
    benchmark_summaries: benchmarkSummaries,
  }
}

function normalizeResults(wire: z.infer<typeof resultsWireSchema>): ResultsResponse {
  const cells = wire.records.map((row, index) => {
    const statusValue = asString(row.status, row.error_type ? 'error' : 'ok')
    const status = ['queued', 'running', 'ok', 'error', 'truncated', 'invalid'].includes(statusValue)
      ? statusValue as ResultsResponse['cells'][number]['status']
      : 'invalid'
    return {
      id: asString(row.id ?? row.cell_id, `${wire.run_id}:${index}`),
      benchmark: asString(row.benchmark),
      task_id: asString(row.task_id),
      strategy: asString(row.strategy_id ?? row.strategy ?? row.condition),
      seed: asNumber(row.seed) ?? 0,
      status,
      success: asBoolean(row.success),
      score: asNumber(row.official_score ?? row.score),
      total_tokens: asNumber(row.total_tokens),
      latency_seconds: (() => { const seconds = asNumber(row.latency_seconds ?? row.duration_sec); if (seconds !== null) return seconds; const milliseconds = asNumber(row.latency_ms); return milliseconds === null ? null : milliseconds / 1000 })(),
      cache_hit_rate: asNumber(row.cache_hit_rate) ?? (() => { const cache = asNumber(row.cache_n); const prompt = asNumber(row.prompt_n); return cache !== null && prompt !== null && cache + prompt > 0 ? cache / (cache + prompt) : null })(),
      turns: asNumber(row.turn_count ?? row.turns),
      error: asString(row.error_message ?? row.error_type) || null,
    }
  })
  return { cells, total: cells.length, page: 1, page_size: Math.max(1, cells.length) }
}

function normalizeTrace(wire: z.infer<typeof traceWireSchema>): TraceResponse {
  const record = wire.record ?? {}
  return {
    run_id: wire.run_id,
    benchmark: asString(record.benchmark),
    task_id: asString(record.task_id),
    strategy: asString(record.strategy_id ?? record.strategy ?? record.condition),
    seed: asNumber(record.seed) ?? 0,
    turns: wire.turns.map((turn, index) => ({
      turn: asNumber(turn.turn ?? turn.turn_idx) ?? index,
      role: asString(turn.role, 'assistant'),
      reasoning: asString(turn.reasoning ?? turn.raw_cot),
      compressed_memory: asString(turn.compressed_memory),
      content: asString(turn.content),
      tool_name: asString(turn.tool_name) || null,
      prompt_tokens: asNumber(turn.prompt_tokens ?? turn.input_tokens),
      completion_tokens: asNumber(turn.completion_tokens ?? turn.output_tokens),
    })),
  }
}

function normalizeReport(wire: z.infer<typeof reportWireSchema>): ReportResponse {
  const reportBase = `${BASE}/runs/${encodeURIComponent(wire.run_id)}/report`
  return {
    status: wire.ready ? 'ready' : 'pending',
    html_url: wire.artifacts.html_url,
    html_download_url: wire.artifacts.html_download_url ?? `${reportBase}?format=html&download=true`,
    markdown_url: wire.artifacts.markdown_url,
    markdown_download_url: wire.artifacts.markdown_download_url ?? `${reportBase}?format=markdown&download=true`,
    json_download_url: wire.artifacts.json_download_url ?? `${reportBase}?format=json&download=true`,
    results_download_url: wire.artifacts.results_download_url
      ?? `${BASE}/runs/${encodeURIComponent(wire.run_id)}/results?download=true`,
    zip_url: wire.artifacts.zip_url,
    narrative_status: wire.summary ? 'ready' : 'none',
  }
}

function experimentPayload(draft: ExperimentDraft) {
  const compressionTimeout = Math.max(
    180,
    ...draft.strategies.map((strategy) => strategy.timeout_seconds ?? 0),
  )
  return {
    name: draft.name,
    hypothesis: draft.hypothesis,
    notes: draft.notes,
    baseline: draft.baseline,
    seeds: draft.seeds,
    benchmarks: draft.benchmarks,
    strategies: draft.strategies,
    generation: {
      temperature: draft.generation.temperature,
      max_tokens: draft.generation.max_tokens,
      max_turns: draft.generation.max_turns,
      context_tokens: draft.generation.context_size,
      compression_timeout_seconds: compressionTimeout,
    },
    pricing: draft.pricing ?? null,
    execution_mode: draft.execution_mode,
    protocol: draft.protocol,
  }
}

export const researchApi = {
  catalog: async () => normalizeCatalog(await rawRequest('/catalog', catalogWireSchema)),
  readiness: async () => normalizeReadiness(await rawRequest('/readiness', readinessWireSchema)),
  runtime: async () => normalizeRuntime(await rawRequest('/runtime', runtimeWireSchema)),
  startRuntime: ({ profileId, modelPath }: { profileId: string; modelPath?: string }) => action('/runtime/start', {
    profile_id: profileId,
    ...(modelPath ? { model_path: modelPath } : {}),
    attach_if_compatible: true,
  }),
  stopRuntime: () => action('/runtime/stop'),
  setupModel: (payload: { profile_id: string }) => rawRequest('/setup/model', setupJobWireSchema, {
    method: 'POST', body: JSON.stringify(payload),
  }),
  setupBenchmark: (benchmarkId: string) => rawRequest(`/setup/benchmarks/${encodeURIComponent(benchmarkId)}`, setupJobWireSchema, { method: 'POST' }),
  setupJobs: () => rawRequest('/setup/jobs', z.array(setupJobWireSchema)),
  setupJob: (id: string) => rawRequest(`/setup/jobs/${encodeURIComponent(id)}`, setupJobWireSchema),

  experiments: async () => (await rawRequest('/experiments', z.array(experimentWireSchema))).map(normalizeExperiment),
  experiment: async (id: string) => normalizeExperiment(await rawRequest(`/experiments/${encodeURIComponent(id)}`, experimentWireSchema)),
  createExperiment: async (draft: ExperimentDraft) => normalizeExperiment(await rawRequest('/experiments', experimentWireSchema, {
    method: 'POST', body: JSON.stringify(experimentPayload(draft)),
  })),
  updateExperiment: async (id: string, draft: ExperimentDraft) => normalizeExperiment(await rawRequest(`/experiments/${encodeURIComponent(id)}`, experimentWireSchema, {
    method: 'PATCH', body: JSON.stringify(experimentPayload(draft)),
  })),
  deleteExperiment: (id: string) => action(`/experiments/${encodeURIComponent(id)}`, undefined, 'DELETE'),
  validateExperiment: async (id: string) => normalizeValidation(await rawRequest(`/experiments/${encodeURIComponent(id)}/validate`, validationWireSchema, { method: 'POST' })),
  launchExperiment: async (id: string) => normalizeRun(await rawRequest(`/experiments/${encodeURIComponent(id)}/runs`, runWireSchema, { method: 'POST' })),

  runs: async () => (await rawRequest('/runs', z.array(runWireSchema))).map(normalizeRun),
  run: async (id: string) => normalizeRun(await rawRequest(`/runs/${encodeURIComponent(id)}`, runWireSchema)),
  pauseRun: (id: string) => action(`/runs/${encodeURIComponent(id)}/pause`),
  resumeRun: (id: string) => action(`/runs/${encodeURIComponent(id)}/resume`),
  cancelRun: (id: string) => action(`/runs/${encodeURIComponent(id)}/cancel`),
  retryFailed: (id: string) => action(`/runs/${encodeURIComponent(id)}/retry-failed`),
  metrics: async (id: string) => normalizeMetrics(await rawRequest(`/runs/${encodeURIComponent(id)}/metrics`, metricsWireSchema)),
  results: async (id: string) => normalizeResults(await rawRequest(`/runs/${encodeURIComponent(id)}/results`, resultsWireSchema)),
  trace: async (id: string, cellId: string) => normalizeTrace(await rawRequest(`/runs/${encodeURIComponent(id)}/traces/${encodeURIComponent(cellId)}`, traceWireSchema)),
  report: async (id: string) => normalizeReport(await rawRequest(`/runs/${encodeURIComponent(id)}/report`, reportWireSchema)),
  generateNarrative: (id: string) => action(`/runs/${encodeURIComponent(id)}/report/narrative`),
  compare: async (runIds: string[]): Promise<ComparisonResponse> => {
    const wire = await rawRequest(
      `/compare?${runIds.map((id) => `run_id=${encodeURIComponent(id)}`).join('&')}`,
      compareWireSchema,
    )
    return {
      compatible: wire.compatible && wire.paired_enabled,
      issues: wire.confounders,
      runs: wire.runs.map(({ run }) => normalizeRun(run)),
      metrics: wire.runs.map(({ run, metrics }) => ({ ...normalizeMetrics(metrics), run_id: run.id })),
    }
  },
}

export const researchEventUrl = (runId: string) => `${BASE}/runs/${encodeURIComponent(runId)}/events`

import { z } from 'zod'

const nullableNumber = z.number().nullable().optional()
const nullableString = z.string().nullable().optional()

export const taskPresetSchema = z.object({
  id: z.string(),
  label: z.string(),
  description: z.string().optional().default(''),
  task_ids: z.array(z.string()).default([]),
  count: nullableNumber,
})

export const benchmarkCatalogSchema = z.object({
  id: z.string(),
  label: z.string(),
  description: z.string().default(''),
  ready: z.boolean().default(false),
  task_count: nullableNumber,
  presets: z.array(taskPresetSchema).default([]),
  requirements: z.array(z.string()).default([]),
})

export const strategyCatalogSchema = z.object({
  id: z.string(),
  label: z.string(),
  description: z.string().default(''),
  kind: z.enum(['canonical', 'custom']).default('canonical'),
  uses_llm: z.boolean().optional().default(false),
  default_selected: z.boolean().optional().default(false),
})

export const modelProfileSchema = z.object({
  id: z.string(),
  label: z.string(),
  repository: z.string().default(''),
  filename: z.string().default(''),
  revision: z.string().default('main'),
  sha256: z.string().default(''),
  expected_size_bytes: z.number().nonnegative().default(0),
  context_size: z.number().positive().default(65536),
  slots: z.number().int().positive().default(1),
  quantization: z.string().default(''),
  architecture: z.enum(['dense', 'moe']).optional(),
  active_parameters_billions: z.number().positive().nullable().optional(),
  quality_note: z.string().default(''),
  speed_note: z.string().default(''),
  recommended: z.boolean().optional().default(false),
})

export const catalogSchema = z.object({
  protocol_version: z.string().default('message_history_v3'),
  model_profile: modelProfileSchema,
  model_profiles: z.array(modelProfileSchema).min(1),
  default_model_profile_id: z.string(),
  benchmarks: z.array(benchmarkCatalogSchema).default([]),
  strategies: z.array(strategyCatalogSchema).default([]),
})

export const readinessSchema = z.object({
  ready: z.boolean().default(false),
  checks: z.array(z.object({
    id: z.string(),
    label: z.string(),
    status: z.enum(['ready', 'warning', 'blocked', 'checking']),
    detail: z.string().default(''),
    command: nullableString,
  })).default([]),
  blockers: z.array(z.string()).default([]),
  warnings: z.array(z.string()).default([]),
  resources: z.object({
    total_memory_gb: nullableNumber,
    available_memory_gb: nullableNumber,
    disk_free_gb: nullableNumber,
    memory_pressure: nullableString,
  }).default({}),
  models: z.array(z.object({
    profile_id: z.string(),
    status: z.enum(['ready', 'missing', 'invalid']),
    path: nullableString,
    detail: z.string().default(''),
  })).default([]),
})

export const runtimeSchema = z.object({
  status: z.enum(['stopped', 'starting', 'ready', 'busy', 'stopping', 'error']).default('stopped'),
  model_id: nullableString,
  gguf_path: nullableString,
  pid: nullableNumber,
  port: nullableNumber,
  context_size: nullableNumber,
  slots: nullableNumber,
  busy_owner: nullableString,
  message: nullableString,
})

export const benchmarkSelectionSchema = z.object({
  id: z.string(),
  preset: z.string().default('smoke'),
  task_ids: z.array(z.string()).default([]),
  n_tasks: nullableNumber,
  sample_seed: nullableNumber,
})

export const strategySelectionSchema = z.object({
  id: z.string(),
  label: z.string(),
  kind: z.enum(['canonical', 'custom']),
  code: nullableString,
  timeout_seconds: nullableNumber,
  params: z.record(z.string(), z.unknown()).optional().default({}),
})

export const experimentDraftSchema = z.object({
  id: z.string().optional(),
  name: z.string().min(1),
  hypothesis: z.string().default(''),
  notes: z.string().default(''),
  baseline: z.string().default('answer_only'),
  seeds: z.array(z.number().int()).min(1),
  benchmarks: z.array(benchmarkSelectionSchema).min(1),
  strategies: z.array(strategySelectionSchema).min(2),
  generation: z.object({
    temperature: z.number().min(0).max(2).default(0),
    max_tokens: z.number().int().positive().default(4096),
    max_turns: z.number().int().positive().default(16),
    context_size: z.number().int().positive().default(65536),
  }).default({ temperature: 0, max_tokens: 4096, max_turns: 16, context_size: 65536 }),
  pricing: z.object({
    label: z.string().default('Perfil configurable'),
    currency: z.literal('USD').default('USD'),
    input_per_million: z.number().nonnegative().default(0),
    output_per_million: z.number().nonnegative().default(0),
  }).nullable().optional().transform((value) => value ?? undefined),
  execution_mode: z.enum(['fake', 'real']).default('real'),
  protocol: z.enum(['message_history_v3', 'imported']).default('message_history_v3'),
  created_at: nullableString,
  updated_at: nullableString,
})

export const experimentValidationSchema = z.object({
  valid: z.boolean(),
  blockers: z.array(z.string()).default([]),
  warnings: z.array(z.string()).default([]),
  total_cells: z.number().int().nonnegative().default(0),
  estimated_seconds: nullableNumber,
  expanded_cells: z.array(z.object({
    benchmark: z.string(),
    task_id: z.string(),
    strategy: z.string(),
    seed: z.number().int(),
  })).optional(),
})

const runStateSchema = z.enum([
  'queued', 'preflight', 'running', 'pause_requested', 'paused', 'finalizing',
  'completed', 'completed_with_errors', 'cancelling', 'cancelled', 'failed',
])

const runProgressSchema = z.object({
  completed_cells: z.number().int().nonnegative().default(0),
  total_cells: z.number().int().nonnegative().default(0),
  failed_cells: z.number().int().nonnegative().default(0),
  percent: z.number().min(0).max(100).default(0),
  elapsed_seconds: nullableNumber,
  eta_low_seconds: nullableNumber,
  eta_high_seconds: nullableNumber,
})

const currentCellSchema = z.object({
  benchmark: z.string(),
  task_id: z.string(),
  strategy: z.string(),
  seed: z.number().int(),
  turn: nullableNumber,
})

export const runSummarySchema = z.object({
  id: z.string(),
  experiment_id: z.string().default(''),
  name: z.string().default('Experimento'),
  state: runStateSchema,
  created_at: z.string().default(''),
  started_at: nullableString,
  finished_at: nullableString,
  progress: runProgressSchema.default({ completed_cells: 0, total_cells: 0, failed_cells: 0, percent: 0 }),
  current_cell: currentCellSchema.nullable().optional(),
  warnings: z.array(z.string()).default([]),
  validity: z.enum(['valid', 'diagnostic', 'pending']).optional(),
})

export const runDetailSchema = runSummarySchema.extend({
  manifest: z.record(z.string(), z.unknown()).optional(),
  pause_requested: z.boolean().optional(),
  failure_reason: nullableString,
  experiment: experimentDraftSchema.nullable().optional(),
})

export const runEventSchema = z.object({
  id: z.union([z.string(), z.number()]).transform(String),
  type: z.enum([
    'run_state', 'cell_started', 'turn_completed', 'cell_completed', 'metric_snapshot',
    'resource_snapshot', 'warning', 'log', 'artifact_ready', 'heartbeat',
  ]),
  timestamp: z.string().default(''),
  message: nullableString,
  payload: z.record(z.string(), z.unknown()).default({}),
})

const strategyMetricSchema = z.object({
  strategy_id: z.string(),
  label: z.string().default(''),
  n: z.number().int().nonnegative().default(0),
  success_rate: nullableNumber,
  mean_score: nullableNumber,
  ci_low: nullableNumber,
  ci_high: nullableNumber,
  total_tokens: nullableNumber,
  prompt_tokens: nullableNumber,
  completion_tokens: nullableNumber,
  compression_tokens: nullableNumber,
  latency_seconds: nullableNumber,
  cache_hit_rate: nullableNumber,
  error_rate: nullableNumber,
})

export const metricsSchema = z.object({
  provisional: z.boolean().default(false),
  gate: z.object({
    status: z.enum(['valid', 'diagnostic', 'pending']).default('pending'),
    label: z.string().default('Pendiente'),
    reasons: z.array(z.string()).default([]),
    paired_coverage: nullableNumber,
  }).default({ status: 'pending', label: 'Pendiente', reasons: [] }),
  strategy_summaries: z.array(strategyMetricSchema).default([]),
  paired_deltas: z.array(z.object({
    benchmark: z.string(),
    strategy_id: z.string(),
    baseline_id: z.string(),
    n_pairs: z.number().int().nonnegative().default(0),
    score_delta: nullableNumber,
    success_delta: nullableNumber,
    token_delta: nullableNumber,
    latency_delta: nullableNumber,
    ci_low: nullableNumber,
    ci_high: nullableNumber,
    p_value: nullableNumber,
  })).default([]),
  benchmark_summaries: z.array(z.object({
    benchmark: z.string(),
    strategy_id: z.string(),
    n: z.number().int().nonnegative().default(0),
    success_rate: nullableNumber,
    mean_score: nullableNumber,
    ci_low: nullableNumber,
    ci_high: nullableNumber,
  })).default([]),
})

export const resultCellSchema = z.object({
  id: z.string(),
  benchmark: z.string(),
  task_id: z.string(),
  strategy: z.string(),
  seed: z.number().int(),
  status: z.enum(['queued', 'running', 'ok', 'error', 'truncated', 'invalid']),
  success: z.boolean().nullable().optional(),
  score: nullableNumber,
  total_tokens: nullableNumber,
  latency_seconds: nullableNumber,
  cache_hit_rate: nullableNumber,
  turns: nullableNumber,
  error: nullableString,
})

export const resultsSchema = z.object({
  cells: z.array(resultCellSchema).default([]),
  total: z.number().int().nonnegative().default(0),
  page: z.number().int().positive().default(1),
  page_size: z.number().int().positive().default(50),
})

export const traceSchema = z.object({
  run_id: z.string(),
  benchmark: z.string(),
  task_id: z.string(),
  strategy: z.string(),
  seed: z.number().int(),
  turns: z.array(z.object({
    turn: z.number().int(),
    role: z.string(),
    reasoning: z.string().default(''),
    compressed_memory: z.string().default(''),
    content: z.string().default(''),
    tool_name: nullableString,
    prompt_tokens: nullableNumber,
    completion_tokens: nullableNumber,
  })).default([]),
})

export const reportSchema = z.object({
  status: z.enum(['pending', 'ready', 'failed']),
  html_url: nullableString,
  html_download_url: nullableString,
  markdown_url: nullableString,
  markdown_download_url: nullableString,
  json_download_url: nullableString,
  results_download_url: nullableString,
  zip_url: nullableString,
  narrative_status: z.enum(['none', 'pending', 'ready', 'failed']).optional(),
  error: nullableString,
})

export const comparisonSchema = z.object({
  compatible: z.boolean(),
  issues: z.array(z.string()).default([]),
  runs: z.array(runSummarySchema).default([]),
  metrics: z.array(metricsSchema.and(z.object({ run_id: z.string() }))).default([]),
})

// Contratos wire del control plane. Los schemas normalizados de arriba son el
// modelo estable que consumen las vistas; api.ts hace explícita la adaptación.
const modelProfileWireSchema = z.object({
  id: z.string(),
  label: z.string(),
  repository: z.string().default(''),
  filename: z.string().default(''),
  revision: z.string().default('main'),
  sha256: z.string().default(''),
  expected_size_bytes: z.number().nonnegative().default(0),
  context_size: z.number().positive().default(65536),
  slots: z.number().int().positive().default(1),
  quantization: z.string().default(''),
  architecture: z.enum(['dense', 'moe']).optional(),
  active_parameters_billions: z.number().positive().nullable().optional(),
  quality_note: z.string().default(''),
  speed_note: z.string().default(''),
  recommended: z.boolean().optional().default(false),
})

export const catalogWireSchema = z.object({
  schema_version: z.union([z.string(), z.number()]).transform(String),
  protocol_version: z.string(),
  benchmarks: z.array(z.object({
    id: z.string(),
    label: z.string(),
    description: z.string().default(''),
    commit: z.string().default(''),
    repo: z.string().default(''),
    license: z.string().nullable().default(null),
    requires_docker: z.boolean().default(false),
    memory_min_gb: z.number().default(0),
    presets: z.array(z.object({
      id: z.string(),
      label: z.string(),
      task_ids: z.array(z.string()),
    })).default([]),
  })),
  strategies: z.array(z.object({
    id: z.string(),
    label: z.string(),
    kind: z.string().default('canonical'),
    default_selected: z.boolean().default(false),
  })),
  model_profile: modelProfileWireSchema,
  model_profiles: z.array(modelProfileWireSchema).optional(),
  default_model_profile_id: z.string().optional(),
  run_states: z.array(z.string()).default([]),
})

export const readinessWireSchema = z.object({
  ready_for_fake: z.boolean(),
  ready_for_real: z.boolean(),
  checked_at: z.string(),
  checks: z.array(z.object({
    id: z.string(),
    label: z.string(),
    status: z.enum(['ready', 'missing', 'blocked', 'warning']),
    detail: z.string().default(''),
    action: z.string().optional(),
  })),
  memory: z.object({
    total_gb: z.number().nullable().default(null),
    available_gb: z.number().nullable().default(null),
    pressure_free_percent: z.number().nullable().default(null),
  }),
  disk: z.object({ free_gb: z.number().nullable().default(null) }),
  blockers: z.array(z.string()).default([]),
  models: z.array(z.object({
    profile_id: z.string(),
    status: z.enum(['ready', 'missing', 'invalid']),
    path: z.string().nullable().optional(),
    detail: z.string().default(''),
  })).default([]),
})

export const runtimeWireSchema = z.object({
  state: z.enum(['stopped', 'starting', 'running', 'external', 'stopping', 'error']),
  managed: z.boolean(),
  healthy: z.boolean(),
  pid: z.number().nullable().default(null),
  base_url: z.string().nullable().default(null),
  model_path: z.string().nullable().default(null),
  profile: z.record(z.string(), z.unknown()).nullable().default(null),
  capabilities: z.record(z.string(), z.unknown()).default({}),
  command: z.array(z.string()).default([]),
  started_at: z.string().nullable().default(null),
  error: z.string().nullable().default(null),
})

export const experimentWireSchema = z.object({
  id: z.string(),
  name: z.string(),
  config: z.record(z.string(), z.unknown()),
  created_at: z.string(),
  updated_at: z.string(),
})

export const validationWireSchema = z.object({
  valid: z.boolean(),
  total_cells: z.number().int().nonnegative(),
  task_count: z.number().int().nonnegative(),
  issues: z.array(z.object({
    level: z.string(),
    code: z.string(),
    message: z.string(),
    benchmark: z.string().nullable().optional(),
  })).default([]),
  expanded_tasks: z.record(z.string(), z.array(z.string())).default({}),
  estimated_seconds: z.number().nullable().default(null),
  estimated_disk_bytes: z.number().int().nonnegative().nullable().default(null),
})

export const runWireSchema = z.object({
  id: z.string(),
  experiment_id: z.string(),
  state: z.string(),
  manifest_hash: z.string().default(''),
  artifact_dir: z.string().default(''),
  total_cells: z.number().int().nonnegative().default(0),
  completed_cells: z.number().int().nonnegative().default(0),
  failed_cells: z.number().int().nonnegative().default(0),
  pause_requested: z.boolean().default(false),
  cancel_requested: z.boolean().default(false),
  current_cell_id: z.string().nullable().default(null),
  error: z.unknown().nullable().default(null),
  created_at: z.string(),
  started_at: z.string().nullable().default(null),
  finished_at: z.string().nullable().default(null),
  updated_at: z.string(),
  progress: z.object({
    fraction: z.number().default(0),
    elapsed_seconds: z.number().nullable().optional(),
    eta_low_seconds: z.number().nullable().optional(),
    eta_high_seconds: z.number().nullable().optional(),
    eta_sample_cells: z.number().int().nonnegative().optional(),
    queued: z.number().int().nonnegative().default(0),
    running: z.number().int().nonnegative().default(0),
    ok: z.number().int().nonnegative().default(0),
    truncated: z.number().int().nonnegative().default(0),
    error: z.number().int().nonnegative().default(0),
    invalid: z.number().int().nonnegative().default(0),
    cancelled: z.number().int().nonnegative().default(0),
  }),
  manifest: z.record(z.string(), z.unknown()).nullable().optional(),
  cells: z.array(z.record(z.string(), z.unknown())).optional(),
})

export const runEventWireSchema = z.object({
  id: z.union([z.string(), z.number()]).transform(String),
  type: z.string(),
  run_id: z.string(),
  cell_id: z.string().nullable().optional(),
  timestamp: z.string(),
  payload: z.record(z.string(), z.unknown()).default({}),
})

export const resultsWireSchema = z.object({
  run_id: z.string(),
  state: z.string(),
  records: z.array(z.record(z.string(), z.unknown())).default([]),
  status_counts: z.record(z.string(), z.number()).default({}),
  artifact_dir: z.string().default(''),
})

const metricRowWireSchema = z.object({
  n: z.number().default(0),
  n_ok: z.number().default(0),
  success_rate: z.number().nullable().optional(),
  mean_score: z.number().nullable().optional(),
  mean_total_tokens: z.number().nullable().optional(),
  mean_prompt_tokens: z.number().nullable().optional(),
  mean_completion_tokens: z.number().nullable().optional(),
  mean_compression_tokens: z.number().nullable().optional(),
  mean_latency_ms: z.number().nullable().optional(),
  mean_monetary_cost: z.number().nullable().optional(),
  monetary_currency: z.string().nullable().optional(),
  cache_hit_rate: z.number().nullable().optional(),
}).passthrough()

export const metricsWireSchema = z.object({
  schema_version: z.union([z.string(), z.number()]).transform(String),
  run_id: z.string(),
  baseline: z.string().default('answer_only'),
  gate: z.object({
    status: z.enum(['interpretable', 'diagnostic']),
    reasons: z.array(z.string()).default([]),
  }),
  n_total: z.number().default(0),
  n_ok: z.number().default(0),
  status_counts: z.record(z.string(), z.number()).default({}),
  by_benchmark: z.record(z.string(), z.object({
    by_strategy: z.record(z.string(), metricRowWireSchema).default({}),
    paired_vs_baseline: z.record(z.string(), z.unknown()).default({}),
  })).default({}),
  provisional: z.boolean().default(false),
})

export const traceWireSchema = z.object({
  run_id: z.string(),
  cell_id: z.string(),
  record: z.record(z.string(), z.unknown()).nullable().default(null),
  turns: z.array(z.record(z.string(), z.unknown())).default([]),
  model_calls: z.array(z.record(z.string(), z.unknown())).default([]),
  artifact_paths: z.record(z.string(), z.unknown()).default({}),
})

export const reportWireSchema = z.object({
  run_id: z.string(),
  ready: z.boolean(),
  gate: z.record(z.string(), z.unknown()).default({}),
  generated_at: z.string().nullable().default(null),
  title: z.string().default('Reporte experimental'),
  summary: z.string().default(''),
  sections: z.array(z.unknown()).default([]),
  artifacts: z.object({
    html_url: z.string().nullable().optional(),
    html_download_url: z.string().nullable().optional(),
    markdown_url: z.string().nullable().optional(),
    markdown_download_url: z.string().nullable().optional(),
    json_download_url: z.string().nullable().optional(),
    results_download_url: z.string().nullable().optional(),
    zip_url: z.string().nullable().optional(),
  }).default({}),
})

export const compareWireSchema = z.object({
  run_ids: z.array(z.string()),
  compatible: z.boolean(),
  confounders: z.array(z.string()).default([]),
  runs: z.array(z.object({
    run: runWireSchema,
    metrics: metricsWireSchema,
  })).default([]),
  paired_enabled: z.boolean(),
})

export const setupJobWireSchema = z.object({
  id: z.string(),
  kind: z.string(),
  state: z.string(),
  request_json: z.record(z.string(), z.unknown()).default({}),
  progress_json: z.record(z.string(), z.unknown()).default({}),
  error_json: z.record(z.string(), z.unknown()).nullable().default(null),
}).passthrough()

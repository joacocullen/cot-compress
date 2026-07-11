import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { worker } from '../../test/worker'
import { researchApi } from './api'

describe('research API adapters', () => {
  it('normaliza el catalog wire sin esconder aliases incompatibles', async () => {
    worker.use(http.get('/api/research/catalog', () => HttpResponse.json({
      schema_version: 2,
      protocol_version: 'message_history_v3',
      benchmarks: [{
        id: 'mtr_bench', label: 'MTR', description: 'Multiturn', commit: 'e9c0608', repo: 'repo',
        license: 'MIT', requires_docker: false, memory_min_gb: 5,
        presets: [
          { id: 'smoke', label: 'Smoke', task_ids: ['fixture-bitquery-1'] },
          { id: 'validated', label: 'Corte validado', task_ids: ['a', 'b'] },
        ],
      }],
      strategies: [{ id: 'answer_only', label: 'Solo respuesta', kind: 'canonical', default_selected: true }],
      model_profile: {
        id: 'qwen-35', label: 'Qwen 35B', repository: 'unsloth/qwen-35', filename: 'qwen-35.gguf',
        expected_size_bytes: 16_800_000_000, context_size: 65536, slots: 1, quantization: 'UD-Q3_K_XL',
        architecture: 'moe', active_parameters_billions: 3, quality_note: 'Más veloz.', speed_note: 'Alto rendimiento.',
      },
      model_profiles: [
        {
          id: 'qwen-35', label: 'Qwen 35B', repository: 'unsloth/qwen-35', filename: 'qwen-35.gguf',
          expected_size_bytes: 16_800_000_000, context_size: 65536, slots: 1, quantization: 'UD-Q3_K_XL',
          architecture: 'moe', active_parameters_billions: 3, quality_note: 'Más veloz.', speed_note: 'Alto rendimiento.',
        },
        {
          id: 'qwen-27', label: 'Qwen 27B', repository: 'unsloth/qwen-27', filename: 'qwen-27.gguf',
          expected_size_bytes: 16_500_000_000, context_size: 65536, slots: 1, quantization: 'Q4_K_M',
          architecture: 'dense', active_parameters_billions: 27, quality_note: 'Más capacidad.', speed_note: 'Más lento.', recommended: true,
        },
      ],
      default_model_profile_id: 'qwen-35',
      run_states: ['queued', 'running'],
    })))

    const catalog = await researchApi.catalog()
    expect(catalog.protocol_version).toBe('message_history_v3')
    expect(catalog.benchmarks[0].presets[0].task_ids).toEqual(['fixture-bitquery-1'])
    expect(catalog.strategies[0].default_selected).toBe(true)
    expect(catalog.model_profile.context_size).toBe(65536)
    expect(catalog.model_profile.filename).toBe('qwen-35.gguf')
    expect(catalog.model_profiles).toHaveLength(2)
    expect(catalog.model_profiles[1]).toMatchObject({ id: 'qwen-27', architecture: 'dense', recommended: true })
    expect(catalog.default_model_profile_id).toBe('qwen-35')
  })

  it('distingue readiness real de readiness fake', async () => {
    worker.use(http.get('/api/research/readiness', () => HttpResponse.json({
      ready_for_fake: true,
      ready_for_real: false,
      checked_at: '2026-07-11T00:00:00Z',
      checks: [{ id: 'llama', label: 'llama.cpp', status: 'missing', detail: 'No instalado', action: 'brew install llama.cpp' }],
      memory: { total_gb: 36, available_gb: 21, pressure_free_percent: 58 },
      disk: { free_gb: 119 },
      blockers: ['Falta llama-server'],
      models: [{ profile_id: 'qwen-27', status: 'missing', path: null, detail: 'Falta descargar.' }],
    })))

    const readiness = await researchApi.readiness()
    expect(readiness.ready).toBe(false)
    expect(readiness.checks[0].status).toBe('blocked')
    expect(readiness.resources.available_memory_gb).toBe(21)
    expect(readiness.models[0]).toMatchObject({ profile_id: 'qwen-27', status: 'missing' })
  })

  it('envía el perfil seleccionado al descargar e iniciar el runtime', async () => {
    let setupPayload: Record<string, unknown> = {}
    let runtimePayload: Record<string, unknown> = {}
    worker.use(
      http.post('/api/research/setup/model', async ({ request }) => {
        setupPayload = await request.json() as Record<string, unknown>
        return HttpResponse.json({
          id: 'job-27', kind: 'model_download', state: 'queued', request_json: setupPayload,
          progress_json: {}, error_json: null,
        })
      }),
      http.post('/api/research/runtime/start', async ({ request }) => {
        runtimePayload = await request.json() as Record<string, unknown>
        return HttpResponse.json({ accepted: true })
      }),
    )

    await researchApi.setupModel({ profile_id: 'qwen-27' })
    await researchApi.startRuntime({ profileId: 'qwen-27', modelPath: '/models/qwen-27.gguf' })

    expect(setupPayload).toEqual({ profile_id: 'qwen-27' })
    expect(runtimePayload).toEqual({
      profile_id: 'qwen-27', model_path: '/models/qwen-27.gguf', attach_if_compatible: true,
    })
  })

  it('mapea runtime running al estado listo de UI', async () => {
    worker.use(http.get('/api/research/runtime', () => HttpResponse.json({
      state: 'running', managed: true, healthy: true, pid: 812, base_url: 'http://127.0.0.1:8080',
      model_path: '/models/qwen.gguf', profile: { id: 'qwen', context_tokens: 65536, slots: 1 },
      capabilities: {}, command: [], started_at: '2026-07-11T00:00:00Z', error: null,
    })))
    const runtime = await researchApi.runtime()
    expect(runtime.status).toBe('ready')
    expect(runtime.managed).toBe(true)
    expect(runtime.port).toBe(8080)
    expect(runtime.context_size).toBe(65536)
  })

  it('traduce context_size de UI al context_tokens del backend', async () => {
    let received: Record<string, unknown> = {}
    worker.use(http.post('/api/research/experiments', async ({ request }) => {
      received = await request.json() as Record<string, unknown>
      return HttpResponse.json({
        id: 'exp-1',
        name: 'Prueba',
        config: received,
        created_at: '2026-07-11T00:00:00Z',
        updated_at: '2026-07-11T00:00:00Z',
      }, { status: 201 })
    }))

    const saved = await researchApi.createExperiment({
      name: 'Prueba', hypothesis: '', notes: '', baseline: 'answer_only', seeds: [42],
      benchmarks: [{ id: 'mtr_bench', preset: 'smoke', task_ids: ['fixture-bitquery-1'] }],
      strategies: [
        { id: 'answer_only', label: 'Solo respuesta', kind: 'canonical' },
        { id: 'full_cot', label: 'Full CoT', kind: 'canonical' },
      ],
      generation: { temperature: 0, max_tokens: 4096, max_turns: 16, context_size: 65536 },
      execution_mode: 'real', protocol: 'message_history_v3',
    })
    const generation = received.generation as Record<string, unknown>
    expect(generation.context_tokens).toBe(65536)
    expect(generation.context_size).toBeUndefined()
    expect(saved.generation.context_size).toBe(65536)
    expect(saved.execution_mode).toBe('real')
  })

  it('acepta issues globales de preflight con benchmark null', async () => {
    worker.use(http.post('/api/research/experiments/exp-1/validate', () => HttpResponse.json({
      valid: true,
      total_cells: 2,
      task_count: 1,
      issues: [{
        level: 'info', code: 'fake_mode',
        message: 'La corrida fake valida el producto, no produce evidencia científica.',
        benchmark: null,
      }],
      expanded_tasks: { mtr_bench: ['fixture-bitquery-1'] },
      estimated_seconds: 0.3,
    })))

    const validation = await researchApi.validateExperiment('exp-1')
    expect(validation.valid).toBe(true)
    expect(validation.warnings).toEqual([
      'La corrida fake valida el producto, no produce evidencia científica.',
    ])
  })

  it('normaliza todas las descargas del reporte y conserva fallback para artifacts viejos', async () => {
    worker.use(http.get('/api/research/runs/run-1/report', () => HttpResponse.json({
      run_id: 'run-1',
      ready: true,
      gate: { status: 'interpretable' },
      generated_at: '2026-07-11T00:00:00Z',
      title: 'Reporte de prueba',
      summary: 'Datos verificados',
      sections: [],
      artifacts: {
        html_url: '/api/research/runs/run-1/report?format=html',
        markdown_url: '/api/research/runs/run-1/report?format=markdown',
        zip_url: '/api/research/runs/run-1/export',
      },
    })))

    const report = await researchApi.report('run-1')
    expect(report.status).toBe('ready')
    expect(report.html_download_url).toBe('/api/research/runs/run-1/report?format=html&download=true')
    expect(report.markdown_download_url).toBe('/api/research/runs/run-1/report?format=markdown&download=true')
    expect(report.json_download_url).toBe('/api/research/runs/run-1/report?format=json&download=true')
    expect(report.results_download_url).toBe('/api/research/runs/run-1/results?download=true')
    expect(report.zip_url).toBe('/api/research/runs/run-1/export')
  })

  it('normaliza métricas anidadas, IC y McNemar sin recalcular cifras en UI', async () => {
    worker.use(http.get('/api/research/runs/run-1/metrics', () => HttpResponse.json({
      schema_version: 2,
      run_id: 'run-1',
      baseline: 'answer_only',
      gate: { status: 'interpretable', reasons: [] },
      n_total: 4,
      n_ok: 4,
      status_counts: { ok: 4 },
      by_benchmark: {
        mtr_bench: {
          by_strategy: {
            answer_only: { n: 2, n_ok: 2, success_rate: 0.5, mean_score: 0.6, score_ci95: [0.4, 0.8], mean_total_tokens: 1000, mean_latency_ms: 1200, cache_hit_rate: 0.4 },
            full_cot: { n: 2, n_ok: 2, success_rate: 1, mean_score: 0.9, score_ci95: [0.8, 1], mean_total_tokens: 1400, mean_prompt_tokens: 900, mean_completion_tokens: 300, mean_compression_tokens: 200, mean_latency_ms: 1800, cache_hit_rate: 0.7 },
          },
          paired_vs_baseline: {
            full_cot: { n_pairs: 2, mean_score_delta: 0.3, score_delta_ci95: [0.1, 0.5], mean_total_token_delta: 400, mean_latency_delta_ms: 600, mcnemar: { p_value: 0.5 } },
          },
        },
      },
      provisional: false,
    })))
    const metrics = await researchApi.metrics('run-1')
    expect(metrics.gate.status).toBe('valid')
    expect(metrics.strategy_summaries.find((row) => row.strategy_id === 'full_cot')?.ci_low).toBe(0.8)
    expect(metrics.strategy_summaries.find((row) => row.strategy_id === 'full_cot')).toMatchObject({ prompt_tokens: 900, completion_tokens: 300, compression_tokens: 200 })
    expect(metrics.paired_deltas[0]).toMatchObject({ benchmark: 'mtr_bench', baseline_id: 'answer_only', latency_delta: 0.6, p_value: 0.5 })
  })
})

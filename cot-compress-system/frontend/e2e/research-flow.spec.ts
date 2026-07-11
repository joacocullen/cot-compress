import { expect, test } from '@playwright/test'

const catalog = {
  schema_version: 2,
  protocol_version: 'message_history_v3',
  benchmarks: [
    { id: 'mtr_bench', label: 'MTR-Bench', description: 'Multiturn reasoning', commit: 'e9c0608', repo: 'mtr', license: 'MIT', requires_docker: false, memory_min_gb: 5, presets: [{ id: 'smoke', label: 'Smoke', task_ids: ['fixture-bitquery-1'] }] },
    { id: 'tau2_bench', label: 'Tau2', description: 'Agentic dialogue', commit: 'd8e915f', repo: 'tau2', license: 'MIT', requires_docker: false, memory_min_gb: 5, presets: [{ id: 'smoke', label: 'Smoke', task_ids: ['7'] }] },
  ],
  strategies: [
    { id: 'answer_only', label: 'Solo respuesta', kind: 'canonical', default_selected: true },
    { id: 'full_cot', label: 'CoT completo', kind: 'canonical', default_selected: true },
  ],
  model_profile: {
    id: 'qwen-35', label: 'Qwen3.6 35B-A3B', repository: 'unsloth/qwen-35', filename: 'qwen-35.gguf',
    expected_size_bytes: 16800000000, context_size: 65536, slots: 1, quantization: 'UD-Q3_K_XL',
    architecture: 'moe', active_parameters_billions: 3, quality_note: 'Ágil para iterar.', speed_note: 'Más rápido en esta Mac.',
  },
  model_profiles: [
    {
      id: 'qwen-35', label: 'Qwen3.6 35B-A3B', repository: 'unsloth/qwen-35', filename: 'qwen-35.gguf',
      expected_size_bytes: 16800000000, context_size: 65536, slots: 1, quantization: 'UD-Q3_K_XL',
      architecture: 'moe', active_parameters_billions: 3, quality_note: 'Ágil para iterar.', speed_note: 'Más rápido en esta Mac.',
    },
    {
      id: 'qwen-27', label: 'Qwen3.5 27B', repository: 'unsloth/qwen-27', filename: 'qwen-27.gguf',
      expected_size_bytes: 16500000000, context_size: 65536, slots: 1, quantization: 'Q4_K_M',
      architecture: 'dense', active_parameters_billions: 27, quality_note: 'Mejor apuesta de capacidad.', speed_note: 'Más lento; activa 27B.', recommended: true,
    },
  ],
  default_model_profile_id: 'qwen-35',
  run_states: [],
}

let fakeRuns: unknown[] = []
let catalogFails = false
let reportReady = true
let reportBecomesReady = false
let reportRequestCount = 0
let runtimeState = 'stopped'
let runtimeProfileId = 'qwen-35'
let modelStatuses: Record<string, 'ready' | 'missing' | 'invalid'> = {}
let lastModelSetup: Record<string, unknown> | null = null
let lastRuntimeStart: Record<string, unknown> | null = null

const completedRun = {
  id: 'run-complete', experiment_id: 'exp-1', state: 'completed', manifest_hash: 'abc', artifact_dir: '/tmp/run',
  total_cells: 2, completed_cells: 2, failed_cells: 0, pause_requested: false, cancel_requested: false,
  current_cell_id: null, error: null, created_at: '2026-07-11T00:00:00Z', started_at: '2026-07-11T00:01:00Z',
  finished_at: '2026-07-11T00:02:00Z', updated_at: '2026-07-11T00:02:00Z',
  progress: { fraction: 1, queued: 0, running: 0, ok: 2, truncated: 0, error: 0, invalid: 0, cancelled: 0 },
  manifest: {}, cells: [],
}

test.beforeEach(async ({ page }) => {
  fakeRuns = []
  catalogFails = false
  reportReady = true
  reportBecomesReady = false
  reportRequestCount = 0
  runtimeState = 'stopped'
  runtimeProfileId = 'qwen-35'
  modelStatuses = { 'qwen-35': 'ready', 'qwen-27': 'missing' }
  lastModelSetup = null
  lastRuntimeStart = null
  await page.route('**/api/research/**', async (route) => {
    const url = new URL(route.request().url())
    const path = url.pathname
    if (path.endsWith('/runtime/start')) {
      lastRuntimeStart = route.request().postDataJSON() as Record<string, unknown>
      runtimeProfileId = String(lastRuntimeStart.profile_id)
      runtimeState = 'running'
      return route.fulfill({ json: { accepted: true } })
    }
    if (path.endsWith('/runtime/stop')) {
      runtimeState = 'stopped'
      return route.fulfill({ json: { accepted: true } })
    }
    if (path.endsWith('/runtime')) {
      const active = runtimeState === 'running' || runtimeState === 'external'
      return route.fulfill({ json: { state: runtimeState, managed: runtimeState === 'running', healthy: active, pid: runtimeState === 'running' ? 812 : null, base_url: active ? 'http://127.0.0.1:8080' : null, model_path: active ? `/models/${runtimeProfileId}.gguf` : null, profile: active ? { id: runtimeProfileId, context_tokens: 65536, slots: 1 } : null, capabilities: {}, command: [], started_at: active ? '2026-07-11T00:00:00Z' : null, error: null } })
    }
    if (path.endsWith('/catalog')) return catalogFails ? route.fulfill({ status: 503, json: { detail: 'catalog offline' } }) : route.fulfill({ json: catalog })
    if (path.endsWith('/setup/model')) {
      lastModelSetup = route.request().postDataJSON() as Record<string, unknown>
      modelStatuses[String(lastModelSetup.profile_id)] = 'ready'
      return route.fulfill({ json: { id: 'model-job', kind: 'model_download', state: 'completed', request_json: lastModelSetup, progress_json: { fraction: 1 }, error_json: null } })
    }
    if (path.endsWith('/setup/jobs')) return route.fulfill({ json: [] })
    if (path.endsWith('/experiments')) return route.fulfill({ json: [] })
    if (path.endsWith('/runs/run-complete/results')) {
      const payload = { run_id: 'run-complete', state: 'completed', records: [{ id: 'cell-1', benchmark: 'mtr_bench', task_id: 'fixture-bitquery-1', strategy_id: 'answer_only', seed: 42, status: 'ok', success: true, score: 1, total_tokens: 900, latency_ms: 1200, cache_n: 300, prompt_n: 600, fidelity_pass: true }], status_counts: { ok: 1 }, artifact_dir: '/tmp/run' }
      if (url.searchParams.get('download') === 'true') {
        return route.fulfill({
          body: JSON.stringify(payload),
          headers: {
            'Content-Type': 'application/json',
            'Content-Disposition': 'attachment; filename="cotcompress-run-complete-results.json"',
          },
        })
      }
      return route.fulfill({ json: payload })
    }
    if (path.endsWith('/runs/run-complete/metrics')) return route.fulfill({ json: { schema_version: 2, run_id: 'run-complete', baseline: 'answer_only', gate: { status: 'interpretable', reasons: [] }, n_total: 1, n_ok: 1, status_counts: { ok: 1 }, by_benchmark: { mtr_bench: { by_strategy: { answer_only: { n: 1, n_ok: 1, success_rate: 1, mean_score: 1, score_ci95: [1, 1], mean_total_tokens: 900, mean_latency_ms: 1200, cache_hit_rate: 0.33 } }, paired_vs_baseline: {} } }, provisional: false } })
    if (path.endsWith('/runs/run-complete/report')) {
      const format = url.searchParams.get('format')
      const download = url.searchParams.get('download') === 'true'
      if (format === 'html') {
        return route.fulfill({
          body: `<!doctype html><title>Reporte</title><h1>Reporte ${reportReady ? 'final' : 'provisional'}</h1>`,
          headers: {
            'Content-Type': 'text/html',
            ...(download ? { 'Content-Disposition': 'attachment; filename="cotcompress-run-complete-report.html"' } : {}),
          },
        })
      }
      if (format === 'markdown') return route.fulfill({
        body: '# Reporte',
        headers: {
          'Content-Type': 'text/markdown',
          ...(download ? { 'Content-Disposition': 'attachment; filename="cotcompress-run-complete-report.md"' } : {}),
        },
      })
      reportRequestCount += 1
      if (reportBecomesReady && reportRequestCount > 1) reportReady = true
      return route.fulfill({ json: {
        run_id: 'run-complete', ready: reportReady, gate: { status: 'interpretable' }, generated_at: '2026-07-11T00:02:00Z',
        title: 'Reporte de prueba', summary: 'Datos verificados', sections: [],
        artifacts: {
          html_url: '/api/research/runs/run-complete/report?format=html',
          html_download_url: '/api/research/runs/run-complete/report?format=html&download=true',
          markdown_url: '/api/research/runs/run-complete/report?format=markdown',
          markdown_download_url: '/api/research/runs/run-complete/report?format=markdown&download=true',
          results_download_url: '/api/research/runs/run-complete/results?download=true',
          zip_url: '/api/research/runs/run-complete/export',
        },
      } })
    }
    if (path.endsWith('/runs/run-complete/export')) return route.fulfill({
      body: 'fake zip',
      headers: { 'Content-Type': 'application/zip', 'Content-Disposition': 'attachment; filename="cotcompress-run-complete.zip"' },
    })
    if (path.endsWith('/runs/run-complete')) return route.fulfill({ json: completedRun })
    if (path.endsWith('/runs')) return route.fulfill({ json: fakeRuns })
    if (path.endsWith('/readiness')) return route.fulfill({ json: { ready_for_fake: true, ready_for_real: Object.values(modelStatuses).some((status) => status === 'ready'), checked_at: '2026-07-11T00:00:00Z', checks: [], memory: { total_gb: 36, available_gb: 22, pressure_free_percent: 60 }, disk: { free_gb: 119 }, blockers: [], models: Object.entries(modelStatuses).map(([profile_id, status]) => ({ profile_id, status, path: status === 'ready' ? `/models/${profile_id}.gguf` : null, detail: status === 'ready' ? 'SHA-256 verificado.' : 'Falta descargar.' })) } })
    return route.fulfill({ status: 404, json: { detail: 'fake route missing' } })
  })
})

test('crea una matriz smoke navegable y conserva el shell', async ({ page }) => {
  await page.goto('/experiments')
  await expect(page.getByRole('heading', { name: 'Experimentos' })).toBeVisible()
  await page.getByRole('link', { name: 'Nuevo experimento' }).click()
  await expect(page.getByRole('heading', { name: 'Diseñar experimento' })).toBeVisible()
  await expect(page.getByText('4', { exact: true })).toBeVisible()
  await expect(page.getByText('celdas experimentales')).toBeVisible()
  await expect(page.getByRole('navigation', { name: 'Navegación principal' })).toBeVisible()
})

test('persiste la preferencia visual', async ({ page }) => {
  await page.goto('/experiments')
  await page.getByRole('button', { name: 'Claro' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
})

test('mantiene el textarea editable pero bloquea envío durante una corrida', async ({ page }) => {
  fakeRuns = [{
    id: 'run-active', experiment_id: 'exp-1', state: 'running', manifest_hash: 'abc', artifact_dir: '/tmp/run',
    total_cells: 8, completed_cells: 2, failed_cells: 0, pause_requested: false, cancel_requested: false,
    current_cell_id: null, error: null, created_at: '2026-07-11T00:00:00Z', started_at: '2026-07-11T00:01:00Z',
    finished_at: null, updated_at: '2026-07-11T00:02:00Z',
    progress: { fraction: 0.25, queued: 5, running: 1, ok: 2, truncated: 0, error: 0, invalid: 0, cancelled: 0 },
    manifest: {},
  }]
  await page.goto('/playground')
  await expect(page.getByText(/Modelo reservado por una corrida/)).toBeVisible()
  const input = page.getByRole('textbox')
  await expect(input).toBeEnabled()
  await input.fill('mensaje para después')
  await expect(page.getByRole('button', { name: 'Enviar' })).toBeDisabled()
})

test('explica el runtime detenido y deja preparar el mensaje sin enviarlo', async ({ page }) => {
  await page.goto('/playground')
  await expect(page.getByText(/El modelo está detenido/)).toBeVisible()
  await expect(page.getByRole('link', { name: 'Ir a Entorno' })).toHaveAttribute('href', '/setup')

  const input = page.getByRole('textbox')
  await input.fill('mensaje preparado')
  await input.press('Enter')
  await expect(input).toHaveValue('mensaje preparado')
  await expect(page.getByRole('button', { name: 'Enviar' })).toBeDisabled()
})

test('habilita Enviar cuando el runtime está listo y no hay corrida activa', async ({ page }) => {
  runtimeState = 'running'
  await page.goto('/playground')

  const input = page.getByRole('textbox')
  await input.fill('hola')
  await expect(page.getByRole('button', { name: 'Enviar' })).toBeEnabled()
})

test('selecciona, persiste, descarga e inicia el perfil 27B', async ({ page }) => {
  await page.goto('/setup')
  const selector = page.getByLabel('Modelo para la sesión')
  await expect(selector).toHaveValue('qwen-35')

  await selector.selectOption('qwen-27')
  await expect(page.getByRole('heading', { name: 'Qwen3.5 27B' })).toBeVisible()
  await expect(page.getByText('Dense · 27B activos')).toBeVisible()
  await expect(page.getByText('Mejor apuesta de capacidad.')).toBeVisible()

  await page.reload()
  await expect(page.getByLabel('Modelo para la sesión')).toHaveValue('qwen-27')

  await page.getByRole('button', { name: /Descargar modelo/ }).click()
  await expect.poll(() => lastModelSetup).toEqual({ profile_id: 'qwen-27' })
  await expect(page.getByRole('button', { name: 'Modelo descargado y verificado' })).toBeDisabled()

  const start = page.getByRole('button', { name: 'Iniciar runtime' })
  await expect(start).toBeEnabled()
  await start.click()
  await expect.poll(() => lastRuntimeStart).toEqual({ profile_id: 'qwen-27', attach_if_compatible: true })
  await expect(page.getByLabel('Modelo para la sesión')).toBeDisabled()
  await expect(page.locator('.runtime-panel dl').getByText('Qwen3.5 27B', { exact: true })).toBeVisible()
})

test('sincroniza la selección con el runtime administrado activo', async ({ page }) => {
  await page.addInitScript(() => window.localStorage.setItem('cotcompress.research.model-profile', 'qwen-27'))
  runtimeState = 'running'
  runtimeProfileId = 'qwen-35'
  await page.goto('/setup')

  await expect(page.getByLabel('Modelo para la sesión')).toHaveValue('qwen-35')
  await expect(page.getByLabel('Modelo para la sesión')).toBeDisabled()
  await expect(page.getByText('El perfil seleccionado no es el activo')).toHaveCount(0)
})

test('no promete detener ni liberar RAM de un servidor externo', async ({ page }) => {
  runtimeState = 'external'
  await page.goto('/setup')

  await expect(page.locator('.runtime-panel dl').getByText('Externo', { exact: true })).toBeVisible()
  await expect(page.getByText('Servidor externo compatible')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Detener y liberar RAM' })).toHaveCount(0)
})

test('bloquea cambios de runtime mientras una corrida reserva el modelo', async ({ page }) => {
  runtimeState = 'running'
  fakeRuns = [{
    id: 'run-active', experiment_id: 'exp-1', state: 'running', manifest_hash: 'abc', artifact_dir: '/tmp/run',
    total_cells: 8, completed_cells: 2, failed_cells: 0, pause_requested: false, cancel_requested: false,
    current_cell_id: 'cell-3', error: null, created_at: '2026-07-11T00:00:00Z', started_at: '2026-07-11T00:01:00Z',
    finished_at: null, updated_at: '2026-07-11T00:02:00Z',
    progress: { fraction: 0.25, queued: 5, running: 1, ok: 2, truncated: 0, error: 0, invalid: 0, cancelled: 0 },
    manifest: {},
  }]
  await page.goto('/setup')

  await expect(page.getByText('Modelo reservado por una corrida')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Detener y liberar RAM' })).toBeDisabled()
})

test('un refresh de una ruta profunda reconstruye resultados desde el backend', async ({ page }) => {
  fakeRuns = [completedRun]
  await page.goto('/runs/run-complete/results')
  await expect(page.getByRole('heading', { name: 'Corrida run-comp' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Apto para interpretación' })).toBeVisible()
  await page.reload()
  await expect(page.getByRole('heading', { name: 'Apto para interpretación' })).toBeVisible()
})

test('dispara descargas de resultados y reporte con nombres estables', async ({ page }) => {
  fakeRuns = [completedRun]
  await page.goto('/runs/run-complete/results')
  const resultsEvent = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Resultados completos · JSON' }).click()
  const resultsDownload = await resultsEvent
  expect(resultsDownload.suggestedFilename()).toBe('cotcompress-run-complete-results.json')

  await page.goto('/runs/run-complete/report')
  const reportEvent = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Descargar reporte' }).click()
  const reportDownload = await reportEvent
  expect(reportDownload.suggestedFilename()).toBe('cotcompress-run-complete-report.html')
})

test('no ofrece un bundle final mientras el reporte sigue pendiente', async ({ page }) => {
  fakeRuns = [completedRun]
  reportReady = false
  await page.goto('/runs/run-complete/report')
  await expect(page.getByText('Exportación disponible al finalizar')).toBeVisible()
  await expect(page.getByRole('link', { name: 'Descargar reporte' })).toHaveCount(0)
  await expect(page.getByRole('link', { name: 'Bundle reproducible' })).toHaveCount(0)
})

test('recarga la vista HTML cuando el reporte pasa de provisional a final', async ({ page }) => {
  fakeRuns = [completedRun]
  reportReady = false
  reportBecomesReady = true
  await page.goto('/runs/run-complete/report')

  const preview = page.frameLocator('iframe')
  await expect(preview.getByRole('heading', { name: 'Reporte provisional' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'Descargar reporte' })).toBeVisible({ timeout: 5000 })
  await expect(preview.getByRole('heading', { name: 'Reporte final' })).toBeVisible()
})

test('un error de contrato se muestra con retry y detalle, no como pantalla vacía', async ({ page }) => {
  catalogFails = true
  await page.goto('/experiments/new')
  await expect(page.getByRole('heading', { name: 'No pudimos cargar esta vista' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Reintentar' })).toBeVisible()
})

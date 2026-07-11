import '@testing-library/jest-dom/vitest'
import { afterAll, afterEach, beforeAll } from 'vitest'
import { worker } from './worker'

beforeAll(() => worker.start({ onUnhandledRequest: 'bypass', quiet: true }))
afterEach(() => worker.resetHandlers())
afterAll(() => worker.stop())

/* oxlint-disable react/only-export-components */
import { lazy, Suspense } from 'react'
import type { ReactElement } from 'react'
import { Navigate, createBrowserRouter } from 'react-router-dom'
import { LoadingState } from '../shared/components/PageState'
import { AppShell } from './AppShell'

const ComparePage = lazy(() => import('../features/research/pages/ComparePage').then((module) => ({ default: module.ComparePage })))
const PlaygroundPage = lazy(() => import('../features/playground/PlaygroundPage').then((module) => ({ default: module.PlaygroundPage })))
const ExperimentEditorPage = lazy(() => import('../features/research/pages/ExperimentEditorPage').then((module) => ({ default: module.ExperimentEditorPage })))
const ExperimentsPage = lazy(() => import('../features/research/pages/ExperimentsPage').then((module) => ({ default: module.ExperimentsPage })))
const NotFoundPage = lazy(() => import('../features/research/pages/NotFoundPage').then((module) => ({ default: module.NotFoundPage })))
const RunLayout = lazy(() => import('../features/research/pages/RunLayout').then((module) => ({ default: module.RunLayout })))
const RunMonitorPage = lazy(() => import('../features/research/pages/RunMonitorPage').then((module) => ({ default: module.RunMonitorPage })))
const RunReportPage = lazy(() => import('../features/research/pages/RunReportPage').then((module) => ({ default: module.RunReportPage })))
const RunResultsPage = lazy(() => import('../features/research/pages/RunResultsPage').then((module) => ({ default: module.RunResultsPage })))
const RunTracesPage = lazy(() => import('../features/research/pages/RunTracesPage').then((module) => ({ default: module.RunTracesPage })))
const SetupPage = lazy(() => import('../features/research/pages/SetupPage').then((module) => ({ default: module.SetupPage })))

function deferred(element: ReactElement) {
  return <Suspense fallback={<LoadingState label="Cargando módulo…" />}>{element}</Suspense>
}

export const appRouter = createBrowserRouter([
  {
    path: '/',
    element: <AppShell />,
    children: [
      { index: true, element: <Navigate to="/playground" replace /> },
      { path: 'playground', element: deferred(<PlaygroundPage />) },
      { path: 'experiments', element: deferred(<ExperimentsPage />) },
      { path: 'experiments/new', element: deferred(<ExperimentEditorPage />) },
      { path: 'experiments/:experimentId/edit', element: deferred(<ExperimentEditorPage />) },
      {
        path: 'runs/:runId',
        element: deferred(<RunLayout />),
        children: [
          { index: true, element: <Navigate to="monitor" replace /> },
          { path: 'monitor', element: deferred(<RunMonitorPage />) },
          { path: 'results', element: deferred(<RunResultsPage />) },
          { path: 'traces', element: deferred(<RunTracesPage />) },
          { path: 'report', element: deferred(<RunReportPage />) },
        ],
      },
      { path: 'compare', element: deferred(<ComparePage />) },
      { path: 'setup', element: deferred(<SetupPage />) },
      { path: '*', element: deferred(<NotFoundPage />) },
    ],
  },
])

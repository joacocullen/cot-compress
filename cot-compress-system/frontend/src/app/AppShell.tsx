import {
  ChatCircleDotsIcon,
  CircleHalfIcon,
  FlaskIcon,
  GearSixIcon,
  GitDiffIcon,
  ListIcon,
  MoonIcon,
  SunIcon,
  XIcon,
} from '@phosphor-icons/react'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { researchApi } from '../features/research/api'
import { researchKeys } from '../features/research/queryKeys'
import { StatusBadge } from '../shared/components/StatusBadge'
import { useTheme } from './theme'

const NAV = [
  { to: '/playground', label: 'Playground', icon: ChatCircleDotsIcon },
  { to: '/experiments', label: 'Experimentos', icon: FlaskIcon },
  { to: '/compare', label: 'Comparar', icon: GitDiffIcon },
  { to: '/setup', label: 'Entorno', icon: GearSixIcon },
]

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const runtime = useQuery({
    queryKey: researchKeys.runtime(),
    queryFn: researchApi.runtime,
    refetchInterval: 5_000,
    retry: false,
  })

  return (
    <div className="research-app">
      <a className="skip-link" href="#main-content">Saltar al contenido</a>
      <button
        className="mobile-nav-toggle"
        type="button"
        aria-label={mobileOpen ? 'Cerrar navegación' : 'Abrir navegación'}
        aria-expanded={mobileOpen}
        onClick={() => setMobileOpen((value) => !value)}
      >
        {mobileOpen ? <XIcon size={20} /> : <ListIcon size={20} />}
      </button>
      <aside className="app-rail" data-open={mobileOpen}>
        <div className="brand-block">
          <span className="brand-mark" aria-hidden="true">C∕T</span>
          <div>
            <strong>CoT-Compress</strong>
            <span>Research Console</span>
          </div>
        </div>

        <nav className="primary-nav" aria-label="Navegación principal">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) => `nav-link ${isActive ? 'is-active' : ''}`}
              onClick={() => setMobileOpen(false)}
            >
              <Icon size={19} weight="regular" aria-hidden="true" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="rail-footer">
          <div className="runtime-mini">
            <span className="rail-label">Runtime</span>
            {runtime.data ? (
              <StatusBadge status={runtime.data.status} />
            ) : runtime.isError ? (
              <StatusBadge status="error" label="Sin conexión" />
            ) : (
              <StatusBadge status="checking" />
            )}
            {runtime.data?.model_id && <small>{runtime.data.model_id}</small>}
          </div>
          <ThemeControl />
          <p className="rail-version">message_history_v3 · local</p>
        </div>
      </aside>
      {mobileOpen && <button className="nav-backdrop" type="button" aria-label="Cerrar navegación" onClick={() => setMobileOpen(false)} />}
      <main id="main-content" className="app-canvas">
        <Outlet />
      </main>
    </div>
  )
}
function ThemeControl() {
  const { theme, setTheme } = useTheme()
  const options = [
    { id: 'system' as const, label: 'Sistema', Icon: CircleHalfIcon },
    { id: 'light' as const, label: 'Claro', Icon: SunIcon },
    { id: 'dark' as const, label: 'Oscuro', Icon: MoonIcon },
  ]

  return (
    <div className="theme-control" aria-label="Tema visual">
      {options.map(({ id, label, Icon }) => (
        <button
          key={id}
          type="button"
          className={theme === id ? 'is-active' : ''}
          aria-label={label}
          aria-pressed={theme === id}
          title={label}
          onClick={() => setTheme(id)}
        >
          <Icon size={15} aria-hidden="true" />
        </button>
      ))}
    </div>
  )
}

import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { StatusBadge } from './StatusBadge'

describe('StatusBadge', () => {
  it('no depende solo del color para comunicar estado', () => {
    render(<StatusBadge status="completed_with_errors" />)
    expect(screen.getByText('Completa con errores')).toBeVisible()
  })
})

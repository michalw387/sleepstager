import { render, screen } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import { Result } from './Result'
import { analysisOf } from './testing'

test('charts have the width of the page before the first resize', () => {
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(1137)
  render(<Result analysis={analysisOf(['N2', 'N2', 'WAKE'])} />)
  const chart = screen.getByLabelText('Sleep stages chosen by the model')
  expect(chart.getAttribute('width')).toBe('1137')
})

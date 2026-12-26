import { expect, test } from 'vitest'
import { agreement, averageBlocks, formatDuration, nightRange, toRuns } from './night'
import { analysisOf } from './testing'

test('equal neighbouring epochs become one run, only inside the range', () => {
  expect(toRuns(['WAKE', 'N1', 'N1', null, 'N1'], { start: 1, end: 5 })).toEqual([
    { stage: 'N1', start: 1, end: 3 },
    { stage: null, start: 3, end: 4 },
    { stage: 'N1', start: 4, end: 5 },
  ])
})

test('the night has a margin that stays inside the recording', () => {
  const analysis = analysisOf(Array(200).fill('N2'))
  analysis.summary = { ...analysis.summary, sleep_start: 70, sleep_end: 190 }
  expect(nightRange(analysis)).toEqual({ start: 10, end: 200 })
})

test('a recording without sleep has no night', () => {
  const analysis = analysisOf(['WAKE'])
  analysis.summary = { ...analysis.summary, sleep_start: null, sleep_end: null }
  expect(nightRange(analysis)).toBeNull()
})

test('epochs the expert did not score do not count in the agreement', () => {
  const analysis = analysisOf(['N1', 'N2', 'N2', 'REM'], ['N1', null, 'N3', 'WAKE'])
  expect(agreement(analysis, { start: 0, end: 3 })).toBe(0.5)
  expect(agreement(analysis, { start: 1, end: 2 })).toBeNull()
  expect(agreement(analysisOf(['N1']), { start: 0, end: 1 })).toBeNull()
})

test('the last block of the average may be shorter', () => {
  expect(averageBlocks([9, 1, 0, 0.5], { start: 1, end: 4 }, 2)).toEqual([
    { start: 1, end: 3, value: 0.5 },
    { start: 3, end: 4, value: 0.5 },
  ])
})

test.each([
  [0, '0 min'],
  [59.5, '1 h 0 min'],
  [335, '5 h 35 min'],
])('%s minutes is %s', (minutes, text) => {
  expect(formatDuration(minutes)).toBe(text)
})

// Calculations behind the chart and the table.

import type { Analysis, Stage } from './types'

/** Epoch numbers; the end is exclusive. */
export interface Range {
  start: number
  end: number
}

export interface Run extends Range {
  stage: Stage | null
}

const MARGIN_SECONDS = 30 * 60

/** Join equal neighbouring epochs, so that a night takes hundreds of shapes, not thousands. */
export function toRuns(stages: (Stage | null)[], range: Range): Run[] {
  const runs: Run[] = []
  for (let epoch = range.start; epoch < range.end; epoch++) {
    const last = runs.at(-1)
    if (last && last.stage === stages[epoch]) last.end = epoch + 1
    else runs.push({ stage: stages[epoch], start: epoch, end: epoch + 1 })
  }
  return runs
}

/** The main sleep period with half an hour around it, or null if there was no sleep. */
export function nightRange({ summary, stages, epoch_seconds }: Analysis): Range | null {
  if (summary.sleep_start === null || summary.sleep_end === null) return null
  const margin = MARGIN_SECONDS / epoch_seconds
  return {
    start: Math.max(0, summary.sleep_start - margin),
    end: Math.min(stages.length, summary.sleep_end + margin),
  }
}

/** Share of the scored epochs in the range where the model and the expert chose the same stage. */
export function agreement({ stages, expert }: Analysis, range: Range): number | null {
  if (!expert) return null
  let scored = 0
  let same = 0
  for (let epoch = range.start; epoch < range.end; epoch++) {
    if (expert[epoch] === null) continue
    scored++
    if (expert[epoch] === stages[epoch]) same++
  }
  return scored ? same / scored : null
}

/** Average confidence in blocks of epochs. Single epochs jump too much to read. */
export function averageBlocks(values: number[], range: Range, size: number): (Range & { value: number })[] {
  const blocks: (Range & { value: number })[] = []
  for (let start = range.start; start < range.end; start += size) {
    const end = Math.min(start + size, range.end)
    const part = values.slice(start, end)
    blocks.push({ start, end, value: part.reduce((sum, v) => sum + v, 0) / part.length })
  }
  return blocks
}

export function formatDuration(minutes: number): string {
  const rounded = Math.round(minutes)
  const hours = Math.floor(rounded / 60)
  return hours ? `${hours} h ${rounded % 60} min` : `${rounded} min`
}

export function formatPercent(share: number): string {
  return `${Math.round(share * 100)}%`
}

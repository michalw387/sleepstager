import type { Stage } from './types'

/** Rows of a hypnogram, from awake at the top to deep sleep at the bottom. */
export const STAGES: { stage: Stage; name: string; description: string }[] = [
  { stage: 'WAKE', name: 'Wake', description: 'awake' },
  { stage: 'REM', name: 'REM', description: 'most dreams happen here' },
  { stage: 'N1', name: 'N1', description: 'falling asleep' },
  { stage: 'N2', name: 'N2', description: 'light sleep' },
  { stage: 'N3', name: 'N3', description: 'deep sleep' },
]

export const stageName = (stage: Stage | null): string =>
  STAGES.find((row) => row.stage === stage)?.name ?? 'not scored'

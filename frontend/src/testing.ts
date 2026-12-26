import type { Analysis, Job, Stage } from './types'

export function analysisOf(stages: Stage[], expert: (Stage | null)[] | null = null): Analysis {
  const summary = {
    sleep_start: 0,
    sleep_end: stages.length,
    total_sleep_minutes: 335,
    sleep_efficiency: 0.94,
    awakenings: 25,
    stage_shares: { N1: 0.1, N2: 0.5, N3: 0.2, REM: 0.2 },
  }
  return {
    epoch_seconds: 30,
    stages,
    confidence: stages.map(() => 0.8),
    expert,
    summary,
    expert_summary: expert && { ...summary, awakenings: 11 },
  }
}

export const jobOf = (changes: Partial<Job> = {}): Job => ({
  id: 'job-1',
  status: 'queued',
  sample: null,
  error: null,
  result: null,
  ...changes,
})

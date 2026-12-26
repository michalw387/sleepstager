// The shapes returned by the API, see src/sleepstager/api.py.

export type Stage = 'WAKE' | 'N1' | 'N2' | 'N3' | 'REM'

export interface Summary {
  sleep_start: number | null
  sleep_end: number | null
  total_sleep_minutes: number
  sleep_efficiency: number | null
  awakenings: number
  stage_shares: Partial<Record<Stage, number>>
}

export interface Analysis {
  epoch_seconds: number
  stages: Stage[]
  confidence: number[]
  expert: (Stage | null)[] | null
  summary: Summary
  expert_summary: Summary | null
}

export interface Job {
  id: string
  status: 'queued' | 'running' | 'done' | 'failed'
  sample: string | null
  error: { code: string; message: string } | null
  result: Analysis | null
}

export interface Sample {
  name: string
  subject: number
  night: number
}

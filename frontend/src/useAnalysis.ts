import { useCallback, useEffect, useRef, useState } from 'react'
import { type Source, SourceError } from './source'
import type { Job } from './types'

const POLL_MS = 1000
const MAX_POLL_FAILURES = 5

export type View =
  | { state: 'empty'; notice?: string }
  | { state: 'sending'; what: string }
  | { state: 'waiting'; job: Job }
  | { state: 'done'; job: Job }
  | { state: 'error'; message: string }

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** Follow one analysis from the request to the result. Starting another drops the current one. */
export function useAnalysis(source: Source, pollMs = POLL_MS) {
  const [view, setView] = useState<View>({ state: 'empty' })
  const current = useRef<AbortController>(null)

  const follow = useCallback(
    async (what: string, start: (signal: AbortSignal) => Promise<Job>) => {
      current.current?.abort()
      const controller = new AbortController()
      current.current = controller
      const { signal } = controller
      const show = (next: View) => {
        if (!signal.aborted) setView(next)
      }
      show({ state: 'sending', what })
      try {
        let job = await start(signal)
        let failures = 0
        while (!signal.aborted && (job.status === 'queued' || job.status === 'running')) {
          show({ state: 'waiting', job })
          await wait(pollMs)
          try {
            job = await source.read(job.id, signal)
            failures = 0
          } catch (error) {
            // A short network failure should not lose an analysis that is still going on.
            const temporary =
              error instanceof SourceError && (error.status === null || error.status >= 500)
            if (!temporary || ++failures >= MAX_POLL_FAILURES) throw error
          }
        }
        if (job.status === 'done') show({ state: 'done', job })
        else show({ state: 'error', message: `${job.error?.message ?? 'The analysis failed'}.` })
      } catch (error) {
        const message = error instanceof SourceError ? error.message : 'Something went wrong.'
        show({ state: 'error', message })
      }
    },
    [source, pollMs],
  )

  const remove = useCallback(
    async (id: string) => {
      try {
        await source.remove(id)
        setView({ state: 'empty', notice: 'The result was deleted.' })
      } catch (error) {
        const message = error instanceof SourceError ? error.message : 'Something went wrong.'
        setView({ state: 'error', message })
      }
    },
    [source],
  )

  useEffect(() => () => current.current?.abort(), [])

  return { view, follow, remove }
}

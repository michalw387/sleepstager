import { useLayoutEffect, useRef, useState } from 'react'
import { Confidence, Hypnogram, TimeAxis } from './Hypnogram'
import { agreement, formatDuration, formatPercent, nightRange, type Range } from './night'
import { STAGES, stageName } from './stages'
import type { Analysis, Stage, Summary } from './types'

const SMOOTHING_SECONDS = 5 * 60

function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(800)
  useLayoutEffect(() => {
    if (!ref.current) return
    // The observer reports only with the next frame, which a tab in the background never gets.
    setWidth((current) => ref.current?.clientWidth || current)
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)))
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [])
  return { ref, width }
}

function describeEpoch(analysis: Analysis, epoch: number): string {
  const time = formatDuration(Math.floor((epoch * analysis.epoch_seconds) / 60))
  const model = `${stageName(analysis.stages[epoch])}, ${formatPercent(analysis.confidence[epoch])} sure`
  const expert = analysis.expert ? ` Expert: ${stageName(analysis.expert[epoch])}.` : ''
  return `At ${time}. Model: ${model}.${expert}`
}

function Charts({ analysis, range }: { analysis: Analysis; range: Range }) {
  const { ref, width } = useWidth()
  const [cursor, setCursor] = useState<number | null>(null)
  const plot = { range, width, cursor, onCursor: setCursor }
  return (
    <div className="charts">
      <p className="readout" aria-live="polite">
        {cursor === null
          ? 'Point at the chart or move the slider to read a single moment.'
          : describeEpoch(analysis, cursor)}
      </p>
      <div ref={ref}>
        <h3>Model</h3>
        <Hypnogram {...plot} stages={analysis.stages} label="Sleep stages chosen by the model" />
        {analysis.expert && (
          <>
            <h3>Expert</h3>
            <Hypnogram {...plot} stages={analysis.expert} label="Sleep stages chosen by the expert" />
          </>
        )}
        <h3>How sure the model is</h3>
        <Confidence
          {...plot}
          values={analysis.confidence}
          blockSize={SMOOTHING_SECONDS / analysis.epoch_seconds}
        />
        <TimeAxis range={range} width={width} epochSeconds={analysis.epoch_seconds} />
        <input
          type="range"
          aria-label="Moment in the recording"
          aria-valuetext={cursor === null ? undefined : describeEpoch(analysis, cursor)}
          min={range.start}
          max={range.end - 1}
          value={cursor ?? range.start}
          onChange={(event) => setCursor(Number(event.target.value))}
        />
      </div>
      <p className="note">
        Time is counted from the start of the recording. Confidence is averaged over 5 minutes.
      </p>
    </div>
  )
}

function StatsTable({ analysis }: { analysis: Analysis }) {
  const { summary, expert_summary: expert } = analysis
  const row = (name: React.ReactNode, value: (summary: Summary) => string) => (
    <tr>
      <th scope="row">{name}</th>
      <td>{value(summary)}</td>
      {expert && <td>{value(expert)}</td>}
    </tr>
  )
  const share = (stage: Stage) => (s: Summary) =>
    s.stage_shares[stage] === undefined ? '-' : formatPercent(s.stage_shares[stage])
  return (
    <table>
      <thead>
        <tr>
          <td />
          <th scope="col">Model</th>
          {expert && <th scope="col">Expert</th>}
        </tr>
      </thead>
      <tbody>
        {row('Time asleep', (s) => formatDuration(s.total_sleep_minutes))}
        {row('Sleep efficiency', (s) =>
          s.sleep_efficiency === null ? '-' : formatPercent(s.sleep_efficiency),
        )}
        {row('Awakenings (estimate)', (s) => String(s.awakenings))}
        {STAGES.filter(({ stage }) => stage !== 'WAKE').map(({ stage, name, description }) => (
          <tr key={stage}>
            <th scope="row">
              <span className={`swatch swatch-${stage}`} />
              {name}, {description}
            </th>
            <td>{share(stage)(summary)}</td>
            {expert && <td>{share(stage)(expert)}</td>}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function Result({ analysis }: { analysis: Analysis }) {
  const night = nightRange(analysis)
  const [whole, setWhole] = useState(false)
  const range = night && !whole ? night : { start: 0, end: analysis.stages.length }
  const agreed = agreement(analysis, night ?? range)
  return (
    <>
      {night ? (
        <label className="toggle">
          <input type="checkbox" checked={whole} onChange={(e) => setWhole(e.target.checked)} />
          Show the whole recording, not only the night
        </label>
      ) : (
        <p className="message">The model found no longer period of sleep in this recording.</p>
      )}
      <Charts key={String(whole)} analysis={analysis} range={range} />
      <section className="numbers">
        <div>
          <h2>The night in numbers</h2>
          {agreed !== null && (
            <p>
              The model and the expert chose the same stage in {formatPercent(agreed)} of the
              30-second epochs of this night.
            </p>
          )}
          <p>
            Sleep efficiency is the time asleep between falling asleep and the last awakening. The
            model tends to miss short awakenings that an expert would mark, so treat their number as an
            estimate.
          </p>
        </div>
        <StatsTable analysis={analysis} />
      </section>
    </>
  )
}

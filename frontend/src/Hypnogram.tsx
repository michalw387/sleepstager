import type { PointerEvent } from 'react'
import { averageBlocks, type Range, toRuns } from './night'
import { STAGES } from './stages'
import type { Stage } from './types'

export const GUTTER = 48 // room for the row names
const ROW = 28
const BLOCK = 14
const AXIS = 24
const CONFIDENCE_HEIGHT = 64
const LOWEST_CONFIDENCE = 0.2 // the best of five stages cannot get less

interface PlotProps {
  range: Range
  width: number
  cursor: number | null
  onCursor: (epoch: number) => void
}

const scale = (range: Range, width: number) => {
  const perEpoch = (width - GUTTER) / (range.end - range.start)
  return (epoch: number) => GUTTER + (epoch - range.start) * perEpoch
}

function trackPointer({ range, width, onCursor }: PlotProps) {
  return (event: PointerEvent<SVGSVGElement>) => {
    const left = event.clientX - event.currentTarget.getBoundingClientRect().left - GUTTER
    const epoch = range.start + Math.floor((left / (width - GUTTER)) * (range.end - range.start))
    if (epoch >= range.start && epoch < range.end) onCursor(epoch)
  }
}

function Cursor({ x, height }: { x: number; height: number }) {
  return <line className="cursor" x1={x} x2={x} y1={0} y2={height} />
}

export function Hypnogram(props: PlotProps & { stages: (Stage | null)[]; label: string }) {
  const { stages, range, width, cursor, label } = props
  const x = scale(range, width)
  const height = STAGES.length * ROW
  const middle = (stage: Stage) =>
    (STAGES.findIndex((row) => row.stage === stage) + 0.5) * ROW
  const runs = toRuns(stages, range)

  return (
    <svg
      className="plot"
      width={width}
      height={height}
      role="img"
      aria-label={label}
      onPointerMove={trackPointer(props)}
      onPointerDown={trackPointer(props)}
    >
      {STAGES.map(({ stage, name }) => (
        <g key={stage}>
          <text x={0} y={middle(stage)} dominantBaseline="central">
            {name}
          </text>
          <line className="row" x1={GUTTER} x2={width} y1={middle(stage)} y2={middle(stage)} />
        </g>
      ))}
      {runs.map((run, index) => {
        const previous = runs[index - 1]
        return (
          previous?.stage &&
          run.stage && (
            <line
              key={run.start}
              className="step"
              x1={x(run.start)}
              x2={x(run.start)}
              y1={middle(previous.stage)}
              y2={middle(run.stage)}
            />
          )
        )
      })}
      {runs.map(
        (run) =>
          run.stage && (
            <rect
              key={run.start}
              className={`stage-${run.stage}`}
              x={x(run.start)}
              y={middle(run.stage) - BLOCK / 2}
              width={Math.max(x(run.end) - x(run.start), 1)}
              height={BLOCK}
            />
          ),
      )}
      {cursor !== null && <Cursor x={x(cursor + 0.5)} height={height} />}
    </svg>
  )
}

export function Confidence(props: PlotProps & { values: number[]; blockSize: number }) {
  const { values, range, width, cursor, blockSize } = props
  const x = scale(range, width)
  const y = (value: number) =>
    8 + ((1 - value) / (1 - LOWEST_CONFIDENCE)) * (CONFIDENCE_HEIGHT - 16)
  const points = averageBlocks(values, range, blockSize).map(
    (block) => `${x((block.start + block.end) / 2).toFixed(1)},${y(block.value).toFixed(1)}`,
  )
  return (
    <svg
      className="plot"
      width={width}
      height={CONFIDENCE_HEIGHT}
      role="img"
      aria-label="How sure the model is over the night"
      onPointerMove={trackPointer(props)}
      onPointerDown={trackPointer(props)}
    >
      {[1, 0.5].map((value) => (
        <g key={value}>
          <text x={0} y={y(value)} dominantBaseline="central">
            {value * 100}%
          </text>
          <line className="row" x1={GUTTER} x2={width} y1={y(value)} y2={y(value)} />
        </g>
      ))}
      <polyline className="confidence" points={points.join(' ')} />
      {cursor !== null && <Cursor x={x(cursor + 0.5)} height={CONFIDENCE_HEIGHT} />}
    </svg>
  )
}

export function TimeAxis(props: { range: Range; width: number; epochSeconds: number }) {
  const { range, width, epochSeconds } = props
  const x = scale(range, width)
  const perHour = 3600 / epochSeconds
  const hours = (range.end - range.start) / perHour
  const step = [1, 2, 4, 8].find((s) => ((width - GUTTER) / hours) * s >= 44) ?? 12
  const ticks: number[] = []
  for (let h = Math.ceil(range.start / perHour / step) * step; h * perHour <= range.end; h += step) {
    ticks.push(h)
  }
  return (
    <svg className="plot" width={width} height={AXIS} aria-hidden="true">
      {ticks.map((hour) => {
        const at = x(hour * perHour)
        const anchor = at > width - 14 ? 'end' : 'middle'
        return (
          <g key={hour}>
            <line className="tick" x1={at} x2={at} y1={0} y2={5} />
            <text x={at} y={17} textAnchor={anchor}>
              {hour} h
            </text>
          </g>
        )
      })}
    </svg>
  )
}

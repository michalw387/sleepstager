import { type ChangeEvent, useEffect, useState } from 'react'
import { Result } from './Result'
import { type Source, SourceError } from './source'
import type { Sample } from './types'
import { useAnalysis } from './useAnalysis'

const REPOSITORY = 'https://github.com/michalw387/sleepstager'
const URL_PARAMETER = 'analysis'

const sampleLabel = ({ subject, night }: Sample) => `Person ${subject}, night ${night}`

/** Keep the analysis in the address, so that refreshing the page does not lose it. */
function rememberInUrl(id: string | null) {
  const url = new URL(window.location.href)
  if (id) url.searchParams.set(URL_PARAMETER, id)
  else url.searchParams.delete(URL_PARAMETER)
  window.history.replaceState(null, '', url)
}

export function App({ source, pollMs }: { source: Source; pollMs?: number }) {
  const { view, follow, remove } = useAnalysis(source, pollMs)
  const [samples, setSamples] = useState<Sample[]>([])
  const [samplesError, setSamplesError] = useState<string | null>(null)
  const [chosen, setChosen] = useState<string | null>(null)

  const startSample = (name: string) => {
    setChosen(name)
    void follow('Opening the recording', (signal) => source.startSample(name, signal))
  }

  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get(URL_PARAMETER)
    if (id) void follow('Opening the result', (signal) => source.read(id, signal))
    source.samples().then(
      (list) => {
        setSamples(list)
        // In the demo results are ready files, so there is no reason to start with an empty page.
        if (!id && !source.canUpload && list.length) {
          setChosen(list[0].name)
          void follow('Opening the recording', (signal) => source.startSample(list[0].name, signal))
        }
      },
      (error: unknown) =>
        setSamplesError(error instanceof SourceError ? error.message : 'Something went wrong.'),
    )
  }, [source, follow])

  const id = view.state === 'waiting' || view.state === 'done' ? view.job.id : null
  const sample = view.state === 'done' ? view.job.sample : chosen
  const deleted = view.state === 'empty' && view.notice !== undefined
  useEffect(() => {
    if (id || deleted) rememberInUrl(id)
  }, [id, deleted])

  const upload = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    event.target.value = '' // so that the same file can be chosen again
    if (!file) return
    setChosen(null)
    const size = Math.max(1, Math.round(file.size / 1024 ** 2))
    void follow(`Sending the file (${size} MB)`, (signal) => source.upload(file, signal))
  }

  return (
    <>
      <header>
        <strong>sleepstager</strong>
        <a href={REPOSITORY}>Code on GitHub</a>
      </header>
      <main>
        <h1>A whole night of sleep, read from one EEG channel</h1>
        <p className="lead">
          A model assigns a sleep stage to every 30 seconds of a recording. Open a sample night to
          compare it with a human expert{source.canUpload && ', or upload your own recording'}.
        </p>

        <div className="picker">
          <div role="group" aria-label="Sample recordings" className="samples">
            {samples.map((item) => (
              <button
                key={item.name}
                type="button"
                aria-pressed={sample === item.name}
                onClick={() => startSample(item.name)}
              >
                {sampleLabel(item)}
              </button>
            ))}
          </div>
          {source.canUpload && (
            <label className="upload">
              Upload an EDF file
              <input type="file" accept=".edf" onChange={upload} />
            </label>
          )}
        </div>
        {samplesError && <p className="message">Samples are not available. {samplesError}</p>}
        {source.canUpload ? (
          <p className="note">
            The file needs an "EEG Fpz-Cz" channel sampled at 100 Hz, 30 minutes to 48 hours long,
            up to 200 MB. It is deleted right after the analysis, the result after 24 hours.
          </p>
        ) : (
          <p className="note">
            This is a demo: these results were calculated in advance. Analysing your own recording
            works in the <a href={REPOSITORY}>full version</a>, which you can run on your computer.
          </p>
        )}

        <div aria-live="polite">
          {view.state === 'empty' && view.notice && <p className="message">{view.notice}</p>}
          {view.state === 'sending' && <p className="message busy">{view.what}</p>}
          {view.state === 'waiting' && (
            <p className="message busy">
              {view.job.status === 'queued' ? 'Waiting in the queue' : 'Analysing the recording'}
            </p>
          )}
        </div>
        {view.state === 'error' && (
          <p className="message error" role="alert">
            {view.message}
          </p>
        )}

        {view.state === 'done' && view.job.result && (
          <>
            <Result key={view.job.id} analysis={view.job.result} />
            <div className="actions">
              <a href={source.exportUrl(view.job.id, 'csv')} download>
                Download CSV
              </a>
              <a href={source.exportUrl(view.job.id, 'json')} download>
                Download JSON
              </a>
              {source.canUpload && (
                <button type="button" onClick={() => void remove(view.job.id)}>
                  Delete the result
                </button>
              )}
            </div>
            {view.problem && (
              <p className="message error" role="alert">
                {view.problem}
              </p>
            )}
          </>
        )}
      </main>
      <footer>
        <p>
          <strong>This is an educational project, not a medical device.</strong> Do not use it to
          diagnose sleep problems.
        </p>
        <p>
          Sample recordings come from the{' '}
          <a href="https://physionet.org/content/sleep-edfx/1.0.0/">Sleep-EDF Expanded</a> database
          on PhysioNet, available under the{' '}
          <a href="https://opendatacommons.org/licenses/by/1-0/">
            Open Data Commons Attribution License
          </a>
          . The model never saw these people during training.
        </p>
      </footer>
    </>
  )
}

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { App } from './App'
import { type Source, SourceError } from './source'
import { analysisOf, jobOf } from './testing'

const SAMPLES = [{ name: 'SC4061', subject: 6, night: 1 }]
const FILE = new File(['edf'], 'night.edf')
const result = analysisOf(['WAKE', 'N2', 'N3'], ['WAKE', 'N2', 'N2'])

const sourceOf = (changes: Partial<Source> = {}): Source => ({
  canUpload: true,
  samples: vi.fn().mockResolvedValue(SAMPLES),
  upload: vi.fn().mockResolvedValue(jobOf()),
  startSample: vi.fn().mockResolvedValue(jobOf({ sample: 'SC4061' })),
  read: vi.fn().mockResolvedValue(jobOf({ status: 'done', result })),
  remove: vi.fn().mockResolvedValue(undefined),
  exportUrl: (id, format) => `/${id}.${format}`,
  ...changes,
})

const show = (source: Source) => render(<App source={source} pollMs={10} />)
const upload = () => userEvent.upload(screen.getByLabelText('Upload an EDF file'), FILE)

beforeEach(() => window.history.replaceState(null, '', '/'))
afterEach(cleanup)

test('an uploaded file goes through the queue to the result', async () => {
  const read = vi
    .fn()
    .mockResolvedValueOnce(jobOf({ status: 'running' }))
    .mockResolvedValue(jobOf({ status: 'done', result }))
  render(<App source={sourceOf({ read })} pollMs={50} />)
  await upload()
  await screen.findByText('Waiting in the queue')
  await screen.findByText('Analysing the recording')
  await screen.findByRole('img', { name: 'Sleep stages chosen by the model' })
  screen.getByText(/same stage in 67%/)
  expect(screen.getByRole('link', { name: 'Download CSV' }).getAttribute('href')).toBe('/job-1.csv')
  expect(window.location.search).toBe('?analysis=job-1')
})

test('the reason of a failed analysis is shown', async () => {
  const error = { code: 'invalid_file', message: 'The file is not a valid EDF recording' }
  show(sourceOf({ read: vi.fn().mockResolvedValue(jobOf({ status: 'failed', error })) }))
  await upload()
  expect((await screen.findByRole('alert')).textContent).toBe(
    'The file is not a valid EDF recording.',
  )
})

test('a short loss of connection does not lose the analysis', async () => {
  const read = vi
    .fn()
    .mockRejectedValueOnce(new SourceError('offline'))
    .mockResolvedValue(jobOf({ status: 'done', result }))
  show(sourceOf({ read }))
  await upload()
  await screen.findByText('The night in numbers')
})

test('a lasting loss of connection is reported', async () => {
  show(sourceOf({ read: vi.fn().mockRejectedValue(new SourceError('offline')) }))
  await upload()
  expect((await screen.findByRole('alert')).textContent).toBe('offline')
})

test('an expired result from the address is reported at once', async () => {
  window.history.replaceState(null, '', '/?analysis=old')
  const read = vi.fn().mockRejectedValue(new SourceError('It has expired.', 404))
  show(sourceOf({ read }))
  expect((await screen.findByRole('alert')).textContent).toBe('It has expired.')
  expect(read).toHaveBeenCalledTimes(1)
})

test('the result can be deleted', async () => {
  const source = sourceOf()
  show(source)
  await upload()
  await userEvent.click(await screen.findByRole('button', { name: 'Delete the result' }))
  await screen.findByText('The result was deleted.')
  expect(source.remove).toHaveBeenCalledWith('job-1')
  expect(window.location.search).toBe('')
})

test('a slow deletion does not replace the analysis opened in the meantime', async () => {
  let finishDeleting = () => {}
  const remove = () => new Promise<void>((resolve) => (finishDeleting = resolve))
  const startSample = vi
    .fn()
    .mockResolvedValue(jobOf({ id: 'job-2', status: 'done', sample: 'SC4061', result }))
  show(sourceOf({ remove, startSample }))
  await upload()
  await userEvent.click(await screen.findByRole('button', { name: 'Delete the result' }))
  await userEvent.click(screen.getByRole('button', { name: 'Person 6, night 1' }))
  await waitFor(() => expect(window.location.search).toBe('?analysis=job-2'))
  await act(async () => finishDeleting())
  screen.getByText('The night in numbers')
  expect(screen.queryByText('The result was deleted.')).toBeNull()
  expect(window.location.search).toBe('?analysis=job-2')
})

test('a failed deletion keeps the result and can be repeated', async () => {
  const remove = vi
    .fn()
    .mockRejectedValueOnce(new SourceError('offline'))
    .mockResolvedValue(undefined)
  show(sourceOf({ remove }))
  await upload()
  await userEvent.click(await screen.findByRole('button', { name: 'Delete the result' }))
  expect((await screen.findByRole('alert')).textContent).toBe('The result was not deleted. offline')
  screen.getByText('The night in numbers')
  await userEvent.click(screen.getByRole('button', { name: 'Delete the result' }))
  await screen.findByText('The result was deleted.')
})

test('deleting a result that has already expired counts as deleted', async () => {
  show(sourceOf({ remove: vi.fn().mockRejectedValue(new SourceError('It has expired.', 404)) }))
  await upload()
  await userEvent.click(await screen.findByRole('button', { name: 'Delete the result' }))
  await screen.findByText('The result was deleted.')
})

test('the slider reads a single epoch', async () => {
  show(sourceOf())
  await upload()
  const slider = await screen.findByRole('slider')
  slider.focus()
  fireEvent.change(slider, { target: { value: '2' } })
  screen.getByText('At 1 min. Model: N3, 80% sure. Expert: N2.')
})

test('the demo opens the first sample and has no upload', async () => {
  const startSample = vi.fn().mockResolvedValue(jobOf({ status: 'done', sample: 'SC4061', result }))
  show(sourceOf({ canUpload: false, startSample }))
  await screen.findByText('The night in numbers')
  await waitFor(() =>
    expect(
      screen.getByRole('button', { name: 'Person 6, night 1' }).getAttribute('aria-pressed'),
    ).toBe('true'),
  )
  expect(screen.queryByLabelText('Upload an EDF file')).toBeNull()
  expect(screen.queryByRole('button', { name: 'Delete the result' })).toBeNull()
})

test('the page works when the samples cannot be loaded', async () => {
  show(sourceOf({ samples: vi.fn().mockRejectedValue(new SourceError('offline')) }))
  await screen.findByText('Samples are not available. offline')
  await upload()
  await screen.findByText('The night in numbers')
})

// Where the results come from: the API, or files saved in advance for the static demo.

import type { Analysis, Job, Sample } from './types'

/** The server has the same limit, but it can only cut the connection, which looks like a failure. */
const MAX_UPLOAD_MB = 200

export type ExportFormat = 'csv' | 'json'

export interface Source {
  canUpload: boolean
  samples(): Promise<Sample[]>
  upload(file: File, signal: AbortSignal): Promise<Job>
  startSample(name: string, signal: AbortSignal): Promise<Job>
  read(id: string, signal: AbortSignal): Promise<Job>
  remove(id: string): Promise<void>
  exportUrl(id: string, format: ExportFormat): string
}

/** A problem with a message that can be shown to the user as it is. */
export class SourceError extends Error {
  readonly status: number | null // null when there was no response at all

  constructor(message: string, status: number | null = null) {
    super(message)
    this.status = status
  }
}

async function request(url: string, options: RequestInit = {}): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, options)
  } catch (error) {
    if (options.signal?.aborted) throw error
    throw new SourceError('The server cannot be reached. Check your connection and try again.')
  }
  if (response.ok) return response
  const body: unknown = await response.json().catch(() => null)
  const detail = body && typeof body === 'object' && 'detail' in body ? body.detail : null
  throw new SourceError(
    typeof detail === 'string' ? `${detail}.` : `The server returned an error (${response.status}).`,
    response.status,
  )
}

const json = async <T>(response: Promise<Response>): Promise<T> => (await response).json()

export const apiSource: Source = {
  canUpload: true,
  samples: () => json(request('/api/samples')),
  upload: async (file, signal) => {
    if (file.size > MAX_UPLOAD_MB * 1024 ** 2) {
      throw new SourceError(`The file is larger than ${MAX_UPLOAD_MB} MB.`)
    }
    return json(request('/api/analyses', { method: 'POST', body: file, signal }))
  },
  startSample: (name, signal) =>
    json(request(`/api/analyses/sample/${encodeURIComponent(name)}`, { method: 'POST', signal })),
  read: (id, signal) => json(request(`/api/analyses/${encodeURIComponent(id)}`, { signal })),
  remove: async (id) => {
    await request(`/api/analyses/${encodeURIComponent(id)}`, { method: 'DELETE' })
  },
  exportUrl: (id, format) => `/api/analyses/${encodeURIComponent(id)}/export?format=${format}`,
}

const readDemo = async (name: string, signal: AbortSignal): Promise<Job> => ({
  id: name,
  status: 'done',
  sample: name,
  error: null,
  result: await json<Analysis>(request(`./demo/${encodeURIComponent(name)}.json`, { signal })),
})

const notInDemo = () => Promise.reject(new SourceError('This is not available in the demo.'))

export const demoSource: Source = {
  canUpload: false,
  samples: () => json(request('./demo/samples.json')),
  startSample: readDemo,
  read: readDemo,
  upload: notInDemo,
  remove: notInDemo,
  exportUrl: (id, format) => `./demo/${encodeURIComponent(id)}.${format}`,
}

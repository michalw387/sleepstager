import { afterEach, expect, test, vi } from 'vitest'
import { apiSource, demoSource } from './source'

const { signal } = new AbortController()
const respond = (body: unknown, status = 200) =>
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status })))

afterEach(() => vi.unstubAllGlobals())

test('an explanation from the server is passed on', async () => {
  respond({ detail: 'Too many recordings are waiting' }, 503)
  await expect(apiSource.samples()).rejects.toMatchObject({
    message: 'Too many recordings are waiting.',
    status: 503,
  })
})

test('a response without an explanation still gives a readable message', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<html>', { status: 502 })))
  await expect(apiSource.samples()).rejects.toThrow('The server returned an error (502).')
})

test('no connection gives a readable message', async () => {
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
  await expect(apiSource.samples()).rejects.toThrow('The server cannot be reached')
})

test('a file over the limit is not sent', async () => {
  respond({})
  const file = new File([], 'big.edf')
  Object.defineProperty(file, 'size', { value: 201 * 1024 ** 2 })
  await expect(apiSource.upload(file, signal)).rejects.toThrow('larger than 200 MB')
  expect(fetch).not.toHaveBeenCalled()
})

test('the demo reads a saved result as a finished job', async () => {
  respond({ stages: ['N2'] })
  const job = await demoSource.startSample('SC4061', signal)
  expect(job).toMatchObject({ id: 'SC4061', status: 'done', result: { stages: ['N2'] } })
  expect(fetch).toHaveBeenCalledWith('./demo/SC4061.json', { signal })
})

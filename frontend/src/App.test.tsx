import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import App from './App'

type Handler = (init: RequestInit | undefined, url: URL) => unknown

const METRICS = { evaluated_images: 4, cer: 0.125, wer: 0.25, exact_match_accuracy: 0.75 }
const HEALTH = {
  status: 'ok', active_job: null, preprocessing_methods: ['original', 'clahe', 'upscale'],
  ocr_engine: { loaded: false, device: 'cpu', initialization_seconds: null, paddleocr_version: '3.8.0', paddlepaddle_version: '3.3.1' },
  limits: { max_upload_mb: 1, max_batch_upload_mb: 5, max_batch_files: 3, max_image_megapixels: 50 },
}
const JOB = {
  job_id: 'job-1', source: 'web', status: 'COMPLETED', created_at: '2026-12-13T10:00:00+00:00',
  preprocessing_methods: ['original', 'clahe'], total_files: 4, pending_files: 0, completed: 3, failed: 1,
  duplicates: 0, unsupported: 0, percent: 100, elapsed_seconds: 9, average_seconds_per_image: 2,
  estimated_seconds_left: null, error: null, can_stop: false, can_resume: true,
}
const NO_TRUTH = {
  status: 'NO_GROUND_TRUTH', batch_id: 'job-1',
  message: 'Accuracy is not available: there is no verified ground truth.',
}
const DASHBOARD = {
  runs: 1, unreadable_runs: [], processed: 14, successful: 11, failed: 2, unreadable: 1, duplicates: 0,
  manual_review: 5, quality_counts: { GOOD: 8, LOW_RESOLUTION: 4 }, average_ocr_seconds: 1.5,
  evaluation: NO_TRUTH, recent_runs: [JOB],
}
const REGION = { text: 'STOP', confidence: 0.912, bounding_box: [[1, 2], [30, 2], [30, 12], [1, 12]] }
const SINGLE = {
  image_name: 'sign.png', preprocessing_method: 'clahe', text: 'STOP', confidence: 0.912, regions: [REGION],
  quality: { label: 'GOOD', issues: [], width: 40, height: 20, brightness: 90, contrast: 40, blur_score: 300 },
  processed_width: 40, processed_height: 20, processing_time_seconds: 1.25,
  original_preview: 'data:image/jpeg;base64,AA', processed_preview: 'data:image/jpeg;base64,BB',
}
const REPORT = {
  report_id: 'job-1', status: 'READY', error: null, created_at: JOB.created_at, available: true, has_batch: true,
  outdated: false, run_status: 'COMPLETED', accuracy_status: 'NOT_CALCULATED', methods: ['original'],
}
const CONTENT = {
  pending_files: 0, status_counts: {}, quality_counts: { GOOD: 3 }, files: [],
  methods: [{
    preprocessing_method: 'original', results: 3, failed: 0, unreadable: 0,
    confidence: { count: 3, median: 0.9, minimum: 0.8, maximum: 1, bin_edges: [0, 0.5, 1], bin_counts: [0, 3] },
    timing: { count: 3, mean: 1, median: 1, percentile_95: 2 },
  }],
  accuracy: { status: 'NOT_CALCULATED', reason: 'No verified ground truth was supplied.' },
  problem_files: [{ image_name: 'bad.png', status: 'FAILED', error: 'Corrupt' }],
  visualizations: { annotated: { 'a.png': ['annotated/a b.png'] }, comparisons: {} },
}
const REVIEW = {
  batch_id: 'job-1', review_confidence_below: 0.8, total: 1, corrected: 0,
  items: [{
    image_name: 'north/a.png', quality_label: 'BLURRY', reasons: ['original: lowest confidence 0.40'], error: null,
    correction: null as null | { text: string; updated_at: string },
    results: [
      { preprocessing_method: 'original', text: 'ST0P', confidence: 0.4, regions: [REGION], processed_width: 40, processed_height: 20, error: null },
      { preprocessing_method: 'clahe', text: '', confidence: null, regions: [], processed_width: 40, processed_height: 20, error: null },
    ],
  }],
}

let routes: Record<string, Handler>
let calls: { key: string; init?: RequestInit }[]

class Failure {
  constructor(readonly status: number, readonly body: unknown) {}
}

beforeEach(() => {
  calls = []
  routes = {
    'GET /api/health': () => HEALTH,
    'GET /api/dashboard': () => DASHBOARD,
    'GET /api/ocr/batch': () => [JOB],
    'GET /api/reports': () => [REPORT],
    'GET /api/reports/job-1': () => ({ ...REPORT, content: CONTENT }),
    'GET /api/review': () => REVIEW,
  }
  vi.stubGlobal('fetch', vi.fn(async (path: string, init?: RequestInit) => {
    const url = new URL(path, 'http://localhost')
    const key = `${init?.method ?? 'GET'} ${url.pathname}`
    calls.push({ key, init })
    const result = routes[key]?.(init, url) ?? new Failure(404, { detail: `No mock for ${key}` })
    const failed = result instanceof Failure
    return new Response(JSON.stringify(failed ? result.body : result), { status: failed ? result.status : 200 })
  }))
})
afterEach(() => vi.unstubAllGlobals())

const open = (path: string) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>)
const body = (key: string) => calls.find((call) => call.key === key)?.init?.body
const image = (name: string, size = 10) => new File([new Uint8Array(size)], name, { type: 'image/png' })

test('dashboard shows totals and hides accuracy without ground truth', async () => {
  open('/')
  const processed = (await screen.findByText('Images processed')).closest('div')!
  expect(within(processed).getByText('14')).toBeTruthy()
  expect(screen.getByText(NO_TRUTH.message)).toBeTruthy()
  expect(screen.queryByText('Exact match')).toBeNull()
})

test('dashboard shows accuracy when it was calculated', async () => {
  routes['GET /api/dashboard'] = () => ({
    ...DASHBOARD,
    evaluation: { status: 'CALCULATED', message: 'Based on 4 images.', batch_id: 'job-1', by_method: [{ preprocessing_method: 'original', quality_label: null, metrics: METRICS }] },
  })
  open('/')
  expect(await screen.findByText('12.5%')).toBeTruthy()
  expect(screen.getByText('75.0%')).toBeTruthy()
})

test('a stopped backend is explained and can be retried', async () => {
  const working = fetch
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
  open('/')
  expect((await screen.findByRole('alert')).textContent).toContain('Cannot reach the backend')
  expect(await screen.findByText(/Backend not reachable/)).toBeTruthy()
  vi.stubGlobal('fetch', working)
  await userEvent.click(screen.getByRole('button', { name: 'Try again' }))
  expect(await screen.findByText('Images processed')).toBeTruthy()
  expect(screen.queryByRole('alert')).toBeNull()
})

test('single image is uploaded and its result shown', async () => {
  routes['POST /api/ocr/single'] = () => SINGLE
  const { container } = open('/single')
  await screen.findByRole('option', { name: 'CLAHE' })
  await userEvent.upload(screen.getByLabelText('Image file'), image('sign.png'))
  await userEvent.selectOptions(screen.getByLabelText('Preprocessing'), 'clahe')
  await userEvent.click(screen.getByRole('button', { name: 'Read text' }))

  expect(await screen.findByText('91.2%')).toBeTruthy()
  expect(screen.getByText(/read in 1.25 s/)).toBeTruthy()
  expect(container.querySelectorAll('svg polygon')).toHaveLength(2)
  expect(container.querySelector('svg')?.getAttribute('viewBox')).toBe('0 0 40 20')
  const form = body('POST /api/ocr/single') as FormData
  expect(form.get('preprocessing_method')).toBe('clahe')
  expect((form.get('file') as File).name).toBe('sign.png')
})

test('single image refuses unsuitable files and shows server errors', async () => {
  routes['POST /api/ocr/single'] = () => new Failure(422, { detail: 'The image is damaged.' })
  open('/single')
  await screen.findByRole('option', { name: 'CLAHE' })
  const input = screen.getByLabelText('Image file')
  fireEvent.change(input, { target: { files: [image('notes.txt')] } })
  expect((await screen.findByRole('alert')).textContent).toContain('not a supported image type')
  fireEvent.change(input, { target: { files: [image('big.png', 1024 * 1024 + 1)] } })
  expect((await screen.findByRole('alert')).textContent).toContain('larger than 1 MB')
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Read text' }).disabled).toBe(true)

  fireEvent.change(input, { target: { files: [image('a.png')] } })
  await userEvent.click(screen.getByRole('button', { name: 'Read text' }))
  expect((await screen.findByRole('alert')).textContent).toContain('The image is damaged.')
})

test('batch upload keeps folder paths and sends the chosen options', async () => {
  routes['POST /api/ocr/batch'] = () => JOB
  open('/batch')
  await userEvent.click(await screen.findByLabelText('Upscale'))
  const nested = image('a.png')
  Object.defineProperty(nested, 'webkitRelativePath', { value: 'signs/north/a.png' })
  fireEvent.change(screen.getByLabelText('Image folder'), { target: { files: [nested, image('notes.txt'), image('b.png')] } })
  expect(screen.getByText(/not supported images: 1/)).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: 'Start processing' }))

  await waitFor(() => expect(body('POST /api/ocr/batch')).toBeTruthy())
  const form = body('POST /api/ocr/batch') as FormData
  expect(JSON.parse(form.get('paths') as string)).toEqual(['signs/north/a.png', 'b.png'])
  expect(form.getAll('preprocessing_methods')).toEqual(['original', 'upscale'])
  expect(form.getAll('files')).toHaveLength(2)
})

test('batch limits are checked before uploading', async () => {
  open('/batch')
  await screen.findByLabelText('Upscale')
  fireEvent.change(screen.getByLabelText('Image files'), { target: { files: ['a', 'b', 'c', 'd'].map((name) => image(`${name}.png`)) } })
  expect((await screen.findByRole('alert')).textContent).toContain('at most 3')
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Start processing' }).disabled).toBe(true)
})

test('a running batch updates, stops and resumes', async () => {
  let job: object = { ...JOB, status: 'RUNNING', percent: 25, pending_files: 3, completed: 1, failed: 0, can_stop: true, can_resume: false }
  routes['GET /api/ocr/batch'] = () => [job]
  routes['POST /api/ocr/batch/job-1/stop'] = () => (job = { ...job, status: 'INTERRUPTED', percent: 50, pending_files: 2, completed: 2, can_stop: false, can_resume: true })
  routes['POST /api/ocr/batch/job-1/resume'] = () => (job = { ...JOB, failed: 0, completed: 4, can_resume: false })
  open('/batch')
  expect((await screen.findByRole('progressbar')).getAttribute('aria-valuenow')).toBe('25')

  await userEvent.click(screen.getByRole('button', { name: 'Stop' }))
  await userEvent.click(await screen.findByRole('button', { name: 'Resume' }))
  await waitFor(() => expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('100'))
  expect(screen.queryByRole('button', { name: 'Resume' })).toBeNull()
})

test('progress is polled while a batch runs', async () => {
  let reads = 0
  routes['GET /api/ocr/batch'] = () => [{ ...JOB, status: 'RUNNING', percent: ++reads * 10 }]
  open('/batch')
  await waitFor(() => expect(reads).toBeGreaterThanOrEqual(2), { timeout: 4000 })
})

test('report has downloads but no accuracy without ground truth', async () => {
  open('/reports?batch=job-1')
  expect(await screen.findByText(/Accuracy was not calculated/)).toBeTruthy()
  expect(screen.queryByText('Accuracy by method')).toBeNull()
  expect(screen.getByRole('link', { name: 'CSV' }).getAttribute('href')).toBe('/api/reports/job-1/download?format=csv')
  expect(screen.getByAltText('Text boxes for a.png').getAttribute('src')).toContain('/api/reports/job-1/files/annotated/a%20b.png')
  expect(screen.getByText('bad.png')).toBeTruthy()
})

test('report shows accuracy and preprocessing comparison', async () => {
  const group = { preprocessing_method: 'original', quality_label: null, metrics: METRICS }
  routes['GET /api/reports/job-1'] = () => ({
    ...REPORT,
    content: {
      ...CONTENT,
      accuracy: {
        status: 'CALCULATED', evaluated_images: 4, by_method: [group], by_quality: [{ ...group, quality_label: 'GOOD' }],
        comparisons: [{ preprocessing_method: 'clahe', paired_images: 4, original: METRICS, processed: { ...METRICS, cer: 0.5 } }],
      },
    },
  })
  open('/reports')
  expect(await screen.findByText('Accuracy by method')).toBeTruthy()
  const comparison = screen.getByText('Original versus preprocessing').closest('section')!
  expect(within(comparison).getByText('50.0%')).toBeTruthy()
})

test('an existing report is replaced only after confirmation', async () => {
  routes['POST /api/reports'] = () => ({ ...REPORT, status: 'BUILDING' })
  open('/reports')
  await userEvent.click(await screen.findByRole('button', { name: 'Rebuild report' }))
  expect(body('POST /api/reports')).toBeUndefined()
  await userEvent.click(screen.getByRole('button', { name: 'Replace report' }))
  await waitFor(() => expect(body('POST /api/reports')).toBe('{"batch_id":"job-1","overwrite":true}'))
})

test('review shows both images and saves a correction', async () => {
  let review = REVIEW
  routes['GET /api/review'] = () => review
  routes['PUT /api/review/job-1/corrections'] = (init) => {
    const correction = { text: JSON.parse(init!.body as string).text, updated_at: JOB.created_at }
    review = { ...REVIEW, corrected: 1, items: [{ ...REVIEW.items[0], correction }] }
    return correction
  }
  open('/review')
  expect((await screen.findByAltText('Original north/a.png')).getAttribute('src')).toBe('/api/ocr/batch/job-1/image?name=north%2Fa.png&method=original')
  expect(screen.getByAltText('north/a.png after CLAHE').getAttribute('src')).toContain('method=clahe')
  expect(screen.getByText('40.0%')).toBeTruthy()
  expect(screen.queryByRole('link', { name: /Export/ })).toBeNull()

  const field = screen.getByLabelText<HTMLTextAreaElement>('Text shown on the sign')
  expect(field.value).toBe('ST0P')
  await userEvent.clear(field)
  await userEvent.type(field, 'STOP')
  await userEvent.click(screen.getByRole('button', { name: 'Save correction' }))

  expect(await screen.findByText(/^Saved .*: STOP$/)).toBeTruthy()
  expect(body('PUT /api/review/job-1/corrections')).toBe('{"image_name":"north/a.png","text":"STOP"}')
  expect(screen.getByRole('link', { name: /Export/ }).getAttribute('href')).toBe('/api/review/job-1/corrections/export')
})

test('an image that cannot be loaded is explained', async () => {
  open('/review')
  fireEvent.error(await screen.findByAltText('Original north/a.png'))
  expect(screen.getByText(/This image cannot be shown/)).toBeTruthy()
})

const SIGNS = {
  configured: true, dataset: 'sorted', dataset_found: true, status: 'INTERRUPTED', preparing: false, error: null,
  images: 2236, read: 10, with_text: 6, failed: 0, seconds_left: null,
  seconds_per_image: null, first: null as string | null, workers: 3,
  classes: [
    { name: 'direction_board_green', images: 2000, example: 'direction_board_green/a.jpg', read: 6, with_text: 6, failed: 0, suggestion: 'OCR', decision: null },
    { name: 'u_turn', images: 200, example: 'u_turn/a.jpg', read: 4, with_text: 0, failed: 0, suggestion: 'NO OCR', decision: null },
    { name: 'stop', images: 36, example: 'stop/a.jpg', read: 0, with_text: 0, failed: 0, suggestion: null, decision: null },
  ],
}
const SIGN = { name: 'direction_board_green/a.jpg', class_name: 'direction_board_green', state: 'text', text: 'पुणे 45 km', confidence: 0.95 }

test('sign classes can be filtered, continued and decided', async () => {
  let data: object = SIGNS
  routes['GET /api/signs'] = () => data
  routes['POST /api/signs/start'] = () => (data = { ...SIGNS, status: 'RUNNING', seconds_left: 7200 })
  routes['PUT /api/signs/decision'] = () => SIGNS
  open('/signs')
  await userEvent.click(await screen.findByRole('button', { name: 'OCR classes (1)' }))
  expect(screen.getByText('direction_board_green')).toBeTruthy()
  expect(screen.queryByText('u_turn')).toBeNull()
  await userEvent.selectOptions(screen.getByLabelText('Final decision for direction_board_green'), 'OCR')
  expect(JSON.parse(body('PUT /api/signs/decision') as string)).toEqual({ class_name: 'direction_board_green', decision: 'OCR' })
  await userEvent.click(screen.getByRole('button', { name: 'Continue reading' }))
  expect(await screen.findByText(/About 2 h 0 min left/)).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Stop' })).toBeTruthy()
})

test('a sign class shows its images, pages and text boxes', async () => {
  HTMLDialogElement.prototype.showModal = vi.fn()
  HTMLDialogElement.prototype.close = vi.fn()
  const queries: string[] = []
  routes['GET /api/signs'] = () => SIGNS
  routes['GET /api/signs/images'] = (_, url) => { queries.push(url.search); return { total: 2000, items: [SIGN] } }
  routes['GET /api/signs/detail'] = () => ({ ...SIGN, regions: [REGION], processed_width: 40, processed_height: 20, error: null })
  open('/signs?class=direction_board_green')
  expect((await screen.findAllByText('1–60 of 2,000')).length).toBe(2)
  await userEvent.click(screen.getByRole('button', { name: /पुणे 45 km/ }))
  expect(await screen.findByText('91.2%')).toBeTruthy()
  await userEvent.click(screen.getAllByRole('button', { name: 'Next' })[0])
  await waitFor(() => expect(queries.at(-1)).toContain('offset=60'))
  await userEvent.selectOptions(screen.getByLabelText('Show'), 'no_text')
  await waitFor(() => expect(queries.at(-1)).toContain('show=no_text'))
  expect(queries.at(-1)).toContain('offset=0')
})

test('one sign class can be read before the others', async () => {
  let data: object = SIGNS
  let asked = ''
  routes['GET /api/signs'] = () => data
  routes['GET /api/signs/images'] = () => ({ total: 1, items: [SIGN] })
  routes['POST /api/signs/start'] = (_, url) => {
    asked = url.search
    return (data = { ...SIGNS, status: 'RUNNING', first: 'u_turn', seconds_per_image: 1 })
  }
  open('/signs?class=u_turn')
  await userEvent.click(await screen.findByRole('button', { name: 'Read this class now' }))
  expect(await screen.findByText(/4 of 200 images. About 3 min 16 s left/)).toBeTruthy()
  expect(asked).toBe('?class_name=u_turn')
})

test('sign classes explain a missing dataset', async () => {
  routes['GET /api/signs'] = () => ({ configured: false })
  open('/signs')
  expect(await screen.findByText(/No dataset is connected/)).toBeTruthy()
})

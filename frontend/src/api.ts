/** Typed access to the local FastAPI backend. */

const BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '')

export type Point = [number, number]

export interface Region {
  text: string
  confidence: number | null
  bounding_box: Point[] | null
}

export interface Quality {
  label: string
  issues: string[]
  width: number
  height: number
  brightness: number
  contrast: number
  blur_score: number
}

export interface Health {
  status: string
  ocr_engine: {
    loaded: boolean
    device: string
    initialization_seconds: number | null
    paddleocr_version: string | null
    paddlepaddle_version: string | null
  }
  active_job: string | null
  preprocessing_methods: string[]
  limits: {
    max_upload_mb: number
    max_batch_upload_mb: number
    max_batch_files: number
    max_image_megapixels: number
  }
}

export interface SingleResult {
  image_name: string
  preprocessing_method: string
  quality: Quality
  text: string
  confidence: number | null
  regions: Region[]
  processed_width: number
  processed_height: number
  processing_time_seconds: number
  original_preview: string
  processed_preview: string
}

export type JobStatus =
  | 'QUEUED' | 'RUNNING' | 'STOPPING' | 'INTERRUPTED' | 'COMPLETED' | 'ABORTED'

export interface Job {
  job_id: string
  source: 'web' | 'command_line'
  status: JobStatus
  created_at: string
  preprocessing_methods: string[]
  total_files: number
  pending_files: number
  completed: number
  failed: number
  duplicates: number
  unsupported: number
  percent: number
  elapsed_seconds: number | null
  average_seconds_per_image: number | null
  estimated_seconds_left: number | null
  error: string | null
  can_stop: boolean
  can_resume: boolean
}

export interface Metrics {
  evaluated_images: number
  cer: number | null
  wer: number | null
  exact_match_accuracy: number | null
}

export interface GroupMetrics {
  preprocessing_method: string
  quality_label: string | null
  metrics: Metrics
}

export interface Comparison {
  preprocessing_method: string
  paired_images: number
  original: Metrics
  processed: Metrics
}

export interface Evaluation {
  status: 'CALCULATED' | 'NOT_CALCULATED' | 'NO_GROUND_TRUTH' | 'INVALID_GROUND_TRUTH'
  message: string
  batch_id: string | null
  evaluated_images?: number
  by_method?: GroupMetrics[]
}

export interface DashboardData {
  runs: number
  unreadable_runs: string[]
  processed: number
  successful: number
  failed: number
  unreadable: number
  duplicates: number
  manual_review: number
  quality_counts: Record<string, number>
  average_ocr_seconds: number | null
  evaluation: Evaluation
  recent_runs: Job[]
}

export interface MethodSummary {
  preprocessing_method: string
  results: number
  failed: number
  unreadable: number
  confidence: {
    count: number
    median: number | null
    minimum: number | null
    maximum: number | null
    bin_edges: number[]
    bin_counts: number[]
  }
  timing: { count: number; mean: number; median: number; percentile_95: number } | null
}

export interface ReportContent {
  pending_files: number
  status_counts: Record<string, number>
  quality_counts: Record<string, number>
  methods: MethodSummary[]
  accuracy: {
    status: string
    reason?: string
    evaluated_images?: number
    by_method?: GroupMetrics[]
    by_quality?: GroupMetrics[]
    comparisons?: Comparison[]
  }
  problem_files: { image_name: string; status: string; error: string | null }[]
  visualizations: {
    annotated: Record<string, string[]>
    comparisons: Record<string, string>
  }
  files: string[]
}

export interface ReportSummary {
  report_id: string
  status: 'BUILDING' | 'READY' | 'FAILED'
  error: string | null
  created_at: string | null
  available: boolean
  has_batch: boolean
  outdated: boolean
  run_status: string | null
  accuracy_status: string | null
  methods: string[]
}

export interface Report extends ReportSummary {
  content: ReportContent | null
}

export interface ReviewItem {
  image_name: string
  quality_label: string
  reasons: string[]
  error: string | null
  results: {
    preprocessing_method: string
    text: string
    confidence: number | null
    regions: Region[]
    processed_width: number | null
    processed_height: number | null
    error: string | null
  }[]
  correction: { text: string; updated_at: string } | null
}

export interface ReviewPage {
  batch_id: string | null
  review_confidence_below?: number
  total: number
  corrected: number
  items: ReviewItem[]
}

export type SignDecision = 'OCR' | 'NO OCR'
export type ImageFilter = 'all' | 'text' | 'no_text' | 'pending' | 'failed'

export interface SignClass {
  name: string
  images: number
  example: string | null
  read: number
  with_text: number
  failed: number
  suggestion: SignDecision | 'CHECK' | null
  decision: SignDecision | null
}

/** Without a dataset only `configured` is sent. */
export interface SignsData {
  configured: boolean
  dataset: string
  dataset_found: boolean
  status: 'NOT_STARTED' | 'RUNNING' | 'STOPPING' | 'INTERRUPTED' | 'COMPLETED'
  preparing: boolean
  error: string | null
  images: number
  read: number
  with_text: number
  failed: number
  seconds_left: number | null
  seconds_per_image: number | null
  /** The class that is read before the others. */
  first: string | null
  workers: number
  classes: SignClass[]
}

export interface SignImageItem {
  name: string
  class_name: string
  state: Exclude<ImageFilter, 'all'>
  text: string
  confidence: number | null
}

export interface SignDetail extends SignImageItem {
  regions: Region[]
  processed_width: number | null
  processed_height: number | null
  error: string | null
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(BASE + path, init)
  } catch (error) {
    if (init?.signal?.aborted) throw error
    throw new ApiError('Cannot reach the backend. Check that FastAPI is running.', 0)
  }
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new ApiError(errorMessage(body, response.status), response.status)
  return body as T
}

/** FastAPI sends a string for our errors and a list for validation errors. */
function errorMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    const messages = detail.map((item) => (item as { msg?: string }).msg).filter(Boolean)
    if (messages.length) return messages.join(' ')
  }
  // Vite answers with an empty 5xx response when the backend is not running.
  if (status >= 500) return 'The backend did not answer correctly. Check that FastAPI is running.'
  return `The request failed (${status}).`
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

const id = encodeURIComponent

export const api = {
  health: (signal?: AbortSignal) => request<Health>('/api/health', { signal }),
  dashboard: (signal?: AbortSignal) => request<DashboardData>('/api/dashboard', { signal }),

  readImage(file: File, method: string) {
    const form = new FormData()
    form.append('file', file)
    form.append('preprocessing_method', method)
    return request<SingleResult>('/api/ocr/single', { method: 'POST', body: form })
  },

  jobs: (signal?: AbortSignal) => request<Job[]>('/api/ocr/batch', { signal }),
  startBatch(files: File[], methods: string[], processDuplicates: boolean) {
    const form = new FormData()
    for (const file of files) form.append('files', file, file.name)
    form.append('paths', JSON.stringify(files.map(relativePath)))
    for (const method of methods) form.append('preprocessing_methods', method)
    form.append('process_duplicates', String(processDuplicates))
    return request<Job>('/api/ocr/batch', { method: 'POST', body: form })
  },
  stopJob: (jobId: string) =>
    request<Job>(`/api/ocr/batch/${id(jobId)}/stop`, { method: 'POST' }),
  resumeJob: (jobId: string) =>
    request<Job>(`/api/ocr/batch/${id(jobId)}/resume`, { method: 'POST' }),
  batchImageUrl: (jobId: string, name: string, method: string) =>
    `${BASE}/api/ocr/batch/${id(jobId)}/image?name=${id(name)}&method=${id(method)}`,

  reports: (signal?: AbortSignal) => request<ReportSummary[]>('/api/reports', { signal }),
  report: (reportId: string, signal?: AbortSignal) =>
    request<Report>(`/api/reports/${id(reportId)}`, { signal }),
  buildReport: (batchId: string, overwrite: boolean) =>
    request<ReportSummary>('/api/reports', json('POST', { batch_id: batchId, overwrite })),
  downloadUrl: (reportId: string, format: string) =>
    `${BASE}/api/reports/${id(reportId)}/download?format=${format}`,
  reportFileUrl: (reportId: string, name: string) =>
    `${BASE}/api/reports/${id(reportId)}/files/${name.split('/').map(id).join('/')}`,

  review: (batchId: string | null, offset: number, limit: number, signal?: AbortSignal) =>
    request<ReviewPage>(
      `/api/review?offset=${offset}&limit=${limit}${batchId ? `&batch_id=${id(batchId)}` : ''}`,
      { signal },
    ),
  saveCorrection: (batchId: string, imageName: string, text: string) =>
    request<{ text: string; updated_at: string }>(
      `/api/review/${id(batchId)}/corrections`,
      json('PUT', { image_name: imageName, text }),
    ),
  signs: (signal?: AbortSignal) => request<SignsData>('/api/signs', { signal }),
  startSigns: (first?: string) =>
    request<SignsData>(`/api/signs/start${first ? `?class_name=${id(first)}` : ''}`, { method: 'POST' }),
  stopSigns: () => request<SignsData>('/api/signs/stop', { method: 'POST' }),
  decideClass: (className: string, decision: SignDecision | null) =>
    request<SignsData>('/api/signs/decision', json('PUT', { class_name: className, decision })),
  signImages: (
    options: { class_name: string; show: ImageFilter; search: string; offset: number; limit: number },
    signal?: AbortSignal,
  ) => request<{ total: number; items: SignImageItem[] }>(
    `/api/signs/images?${new URLSearchParams(Object.entries(options).map(([key, value]) => [key, String(value)]))}`,
    { signal },
  ),
  signDetail: (name: string, signal?: AbortSignal) =>
    request<SignDetail>(`/api/signs/detail?name=${id(name)}`, { signal }),
  signImageUrl: (name: string, size: number) =>
    `${BASE}/api/signs/image?name=${id(name)}&size=${size}`,
  signsExportUrl: (kind: 'classes' | 'images') => `${BASE}/api/signs/export?kind=${kind}`,

  correctionsUrl: (batchId: string) => `${BASE}/api/review/${id(batchId)}/corrections/export`,
}

/** A folder upload keeps its subfolders, so equal names do not collide. */
export function relativePath(file: File): string {
  return file.webkitRelativePath || file.name
}

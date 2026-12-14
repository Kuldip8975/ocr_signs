import { useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api, type ReviewItem } from '../api'
import { SignImage } from '../components/SignImage'
import { Empty, ErrorNote, jobName, Loading, Notice, Page, Panel } from '../components/ui'
import { dateTime, label, percent } from '../format'
import { useApi } from '../useApi'

const PAGE_SIZE = 10

export default function Review() {
  const [params, setParams] = useSearchParams()
  const batch = params.get('batch')
  const offset = Math.max(0, Number(params.get('offset')) || 0)
  const jobs = useApi('jobs', api.jobs)
  const { data, error, reload } = useApi(`review ${batch} ${offset}`, (signal) =>
    api.review(batch, offset, PAGE_SIZE, signal))
  const batchId = data?.batch_id ?? batch
  const choices = (jobs.data ?? []).filter((job) => job.completed + job.failed > 0)

  function go(next: number) {
    setParams({ ...(batchId && { batch: batchId }), offset: String(next) })
    window.scrollTo(0, 0)
  }

  return (
    <Page
      title="Manual review" description="Images that are worth checking by eye. An image that is not listed can still be wrong."
      actions={data && data.batch_id && data.corrected > 0 && (
        <a className="button" href={api.correctionsUrl(data.batch_id)} download>Export corrections (CSV)</a>
      )}
    >
      {choices.length > 0 && (
        <label className="block max-w-md text-sm">
          <span className="mb-1.5 block text-muted">Batch</span>
          <select className="field" value={batchId ?? ''} onChange={(event) => setParams({ batch: event.target.value })}>
            {choices.map((job) => <option key={job.job_id} value={job.job_id}>{jobName(job)}</option>)}
          </select>
        </label>
      )}
      {error && <ErrorNote onRetry={reload}>{error}</ErrorNote>}
      {!data ? !error && <Loading /> : data.total === 0 || !data.batch_id ? (
        <Panel><Empty>{data.batch_id ? 'No images in this batch were flagged.' : 'No batches have been processed yet.'}</Empty></Panel>
      ) : (
        <>
          <Notice>Corrections are saved separately. Ground-truth files are never changed: check the exported CSV before you copy anything into them.</Notice>
          <p className="text-sm text-muted">Flagged: {data.total}. Corrected: {data.corrected}.</p>
          {data.items.map((item) => (
            <ReviewCard key={`${data.batch_id} ${item.image_name}`} batchId={data.batch_id!} item={item} onSaved={reload} />
          ))}
          {data.total > PAGE_SIZE && (
            <div className="flex items-center gap-3 text-sm">
              <button className="button" disabled={offset === 0} onClick={() => go(Math.max(0, offset - PAGE_SIZE))}>Previous</button>
              <span>{offset + 1}–{Math.min(offset + PAGE_SIZE, data.total)} of {data.total}</span>
              <button className="button" disabled={offset + PAGE_SIZE >= data.total} onClick={() => go(offset + PAGE_SIZE)}>Next</button>
            </div>
          )}
        </>
      )}
    </Page>
  )
}

function ReviewCard({ batchId, item, onSaved }: { batchId: string; item: ReviewItem; onSaved: () => void }) {
  const firstProcessed = item.results.find((result) => result.preprocessing_method !== 'original')
  const [method, setMethod] = useState((firstProcessed ?? item.results[0])?.preprocessing_method ?? 'original')
  const [text, setText] = useState(item.correction?.text ?? item.results.find((result) => result.text)?.text ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const shown = item.results.find((result) => result.preprocessing_method === method)

  async function submit(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.saveCorrection(batchId, item.image_name, text)
      onSaved()
    } catch (problem) {
      setError((problem as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel title={item.image_name} note={`Quality: ${label(item.quality_label)}. Flagged: ${item.reasons.join('; ')}`}>
      <div className="space-y-5">
        {item.error ? <Notice>{item.error}</Notice> : (
          <>
            <div className="grid gap-4 lg:grid-cols-2">
              <figure className="min-w-0">
                <figcaption className="mb-2 text-sm text-muted">Original image</figcaption>
                <SignImage src={api.batchImageUrl(batchId, item.image_name, 'original')} alt={`Original ${item.image_name}`} />
              </figure>
              <figure className="min-w-0">
                <figcaption className="mb-2 text-sm text-muted">As read by OCR: {label(method)}</figcaption>
                <SignImage
                  src={api.batchImageUrl(batchId, item.image_name, method)} alt={`${item.image_name} after ${label(method)}`}
                  regions={shown?.regions} width={shown?.processed_width} height={shown?.processed_height}
                />
              </figure>
            </div>
            <div className="overflow-x-auto">
              <table className="table w-full">
                <thead><tr><th>Method</th><th>OCR text</th><th>Confidence</th><th>Image</th></tr></thead>
                <tbody>
                  {item.results.map((result) => (
                    <tr key={result.preprocessing_method}>
                      <td>{label(result.preprocessing_method)}</td>
                      <td className="whitespace-pre-wrap">{result.error ?? (result.text || <span className="text-muted">No text found</span>)}</td>
                      <td>{percent(result.confidence)}</td>
                      <td>
                        <button className="button" aria-pressed={method === result.preprocessing_method} disabled={method === result.preprocessing_method} onClick={() => setMethod(result.preprocessing_method)}>
                          {method === result.preprocessing_method ? 'Shown' : 'Show'}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
        <form onSubmit={submit} className="space-y-3">
          <label className="block text-sm">
            <span className="mb-1.5 block text-muted">Text shown on the sign</span>
            <textarea className="field" rows={2} maxLength={2000} value={text} onChange={(event) => setText(event.target.value)} />
          </label>
          {error && <ErrorNote>{error}</ErrorNote>}
          <div className="flex flex-wrap items-center gap-3">
            <button className="button button-primary" disabled={busy || !text.trim()}>Save correction</button>
            <span role="status" className="text-sm text-muted">
              {item.correction ? `Saved ${dateTime(item.correction.updated_at)}: ${item.correction.text}` : 'Not corrected yet'}
            </span>
          </div>
        </form>
      </div>
    </Panel>
  )
}

import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api, type GroupMetrics, type Job, type Report, type ReportContent } from '../api'
import { BarPlot } from '../components/charts'
import { SignImage } from '../components/SignImage'
import { Empty, ErrorNote, jobName, Loading, Notice, Page, Panel, Status } from '../components/ui'
import { dateTime, jobActive, label, percent, seconds } from '../format'
import { useApi } from '../useApi'

const DOWNLOADS = [
  ['csv', 'CSV'], ['json', 'JSON'], ['markdown', 'Markdown'], ['review', 'Review list'], ['zip', 'All files (ZIP)'],
]
const GALLERY_SIZE = 6

export default function Reports() {
  const [params, setParams] = useSearchParams()
  const jobs = useApi('jobs', api.jobs)
  const reports = useApi('reports', api.reports, (data) =>
    data?.some((report) => report.status === 'BUILDING') ? 1500 : 15000)

  const finished = (jobs.data ?? []).filter((job) => !jobActive(job.status) && job.completed + job.failed > 0)
  // A report can outlive its batch folder, so list both.
  const orphans = (reports.data ?? []).filter(({ report_id }) => !finished.some((job) => job.job_id === report_id))
  const choices = [
    ...finished.map((job: Job) => ({ id: job.job_id, name: jobName(job) })),
    ...orphans.map(({ report_id }) => ({ id: report_id, name: report_id })),
  ]
  const requested = params.get('batch')
  const selected = choices.find(({ id }) => id === requested)?.id ?? choices[0]?.id
  const summary = reports.data?.find(({ report_id }) => report_id === selected)
  const error = jobs.error ?? reports.error

  return (
    <Page title="Reports" description="Results for one batch at a time.">
      {error && <ErrorNote onRetry={() => { jobs.reload(); reports.reload() }}>{error}</ErrorNote>}
      {!jobs.data || !reports.data ? !error && <Loading /> : !selected ? (
        <Panel><Empty>No finished batches yet. Reports appear here after a batch is processed.</Empty></Panel>
      ) : (
        <>
          <label className="block max-w-md text-sm">
            <span className="mb-1.5 block text-muted">Batch</span>
            <select className="field" value={selected} onChange={(event) => setParams({ batch: event.target.value })}>
              {choices.map(({ id, name }) => <option key={id} value={id}>{name}</option>)}
            </select>
          </label>
          {summary
            ? <ReportView key={selected} id={selected} version={`${summary.status}${summary.created_at}${summary.outdated}`} onChange={reports.reload} />
            : <BuildReport id={selected} onChange={reports.reload} />}
        </>
      )}
    </Page>
  )
}

function useBuild(id: string, onChange: () => void) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  async function build(overwrite: boolean) {
    setBusy(true)
    setError(null)
    try {
      await api.buildReport(id, overwrite)
    } catch (problem) {
      setError((problem as Error).message)
    } finally {
      setBusy(false)
      onChange()
    }
  }
  return { busy, error, build }
}

function BuildReport({ id, onChange }: { id: string; onChange: () => void }) {
  const { busy, error, build } = useBuild(id, onChange)
  return (
    <Panel title="No report yet">
      <div className="space-y-4">
        <p className="text-sm text-muted">Build a report to see charts and annotated images for this batch.</p>
        {error && <ErrorNote>{error}</ErrorNote>}
        <button className="button button-primary" disabled={busy} onClick={() => build(false)}>Build report</button>
      </div>
    </Panel>
  )
}

function ReportView({ id, version, onChange }: { id: string; version: string; onChange: () => void }) {
  const { data: report, error, reload } = useApi(`report ${id} ${version}`, (signal) => api.report(id, signal))
  if (error) return <ErrorNote onRetry={reload}>{error}</ErrorNote>
  if (!report) return <Loading />
  return (
    <>
      <ReportHeader report={report} onChange={onChange} />
      {report.content && report.status !== 'BUILDING' && <Content report={report} content={report.content} />}
    </>
  )
}

function ReportHeader({ report, onChange }: { report: Report; onChange: () => void }) {
  const { busy, error, build } = useBuild(report.report_id, onChange)
  const [confirming, setConfirming] = useState(false)
  const building = report.status === 'BUILDING'
  return (
    <Panel
      title="Report" note={report.created_at ? `Created ${dateTime(report.created_at)}` : undefined}
      actions={<span role="status" className="text-sm"><Status value={report.status} /></span>}
    >
      <div className="space-y-4">
        {building && <Loading>Building the report. This takes longer for large batches.</Loading>}
        {report.error && <ErrorNote>The report could not be built. {report.error}</ErrorNote>}
        {error && <ErrorNote>{error}</ErrorNote>}
        {report.outdated && !building && <Notice>The results or ground truth changed after this report was built. Rebuild it to include the changes.</Notice>}
        {!building && (
          <div className="flex flex-wrap gap-2">
            {report.available && DOWNLOADS.map(([format, name]) => (
              <a key={format} className="button" href={api.downloadUrl(report.report_id, format)} download>{name}</a>
            ))}
            {report.has_batch && !confirming && (
              <button className="button" disabled={busy} onClick={() => (report.available ? setConfirming(true) : build(false))}>
                {report.available ? 'Rebuild report' : 'Build report'}
              </button>
            )}
          </div>
        )}
        {confirming && !building && (
          <div className="flex flex-wrap items-center gap-3 rounded-md border border-warning/60 px-4 py-3 text-sm">
            <span>Rebuilding replaces the existing report files for this batch.</span>
            <button className="button button-primary" disabled={busy} onClick={() => { setConfirming(false); void build(true) }}>Replace report</button>
            <button className="button" onClick={() => setConfirming(false)}>Cancel</button>
          </div>
        )}
      </div>
    </Panel>
  )
}

const rates = ({ metrics }: GroupMetrics) => ({
  cer: metrics.cer, wer: metrics.wer, exact: metrics.exact_match_accuracy,
})
const RATES = [
  ['cer', 'Character error rate', 'Lower is better'],
  ['wer', 'Word error rate', 'Lower is better'],
  ['exact', 'Exact match', 'Higher is better'],
] as const

/** One scale for every rate chart; error rates can exceed 100%. */
const rateLimit = (values: (number | null)[]) => Math.max(1, ...values.map((value) => value ?? 0))

function Content({ report, content }: { report: Report; content: ReportContent }) {
  const { methods, accuracy } = content
  return (
    <>
      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="OCR performance">
          <BarPlot
            title="Seconds per image" horizontal format={(value) => `${Number(value.toFixed(2))} s`}
            series={[{ key: 'median', name: 'Median' }, { key: 'slow', name: '95th percentile' }]}
            data={methods.map((item) => ({
              name: label(item.preprocessing_method), median: item.timing?.median ?? null, slow: item.timing?.percentile_95 ?? null,
            }))}
          />
        </Panel>
        <Panel title="Image quality">
          {Object.keys(content.quality_counts).length === 0 ? <Empty>No image could be measured.</Empty> : (
            <BarPlot
              title="Images by quality" horizontal series={[{ key: 'images', name: 'Images' }]}
              data={Object.entries(content.quality_counts).map(([name, images]) => ({ name: label(name), images }))}
            />
          )}
        </Panel>
      </div>
      <Panel title="Results by method">
        <div className="overflow-x-auto">
          <table className="table w-full">
            <thead><tr><th>Method</th><th>Results</th><th>Failed</th><th>Unreadable</th><th>Median confidence</th><th>Median time</th></tr></thead>
            <tbody>
              {methods.map((item) => (
                <tr key={item.preprocessing_method}>
                  <td>{label(item.preprocessing_method)}</td><td>{item.results}</td><td>{item.failed}</td><td>{item.unreadable}</td>
                  <td>{percent(item.confidence.median)}</td><td>{seconds(item.timing?.median)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel title="Confidence distribution" note="Confidence is the OCR engine's own score. It is not accuracy.">
        <div className="grid gap-6 lg:grid-cols-2">
          {methods.map(({ preprocessing_method: method, confidence }) => confidence.count === 0
            ? <Notice key={method}>{label(method)}: no text was found, so there are no scores.</Notice>
            : (
              <BarPlot
                key={method} title={`${label(method)} (${confidence.count} results)`} series={[{ key: 'results', name: 'Results' }]}
                data={confidence.bin_counts.map((results, index) => ({
                  name: `${Math.round(confidence.bin_edges[index] * 100)}–${Math.round(confidence.bin_edges[index + 1] * 100)}%`, results,
                }))}
              />
            ))}
        </div>
      </Panel>
      {accuracy.status === 'CALCULATED' ? <Accuracy accuracy={accuracy} /> : (
        <Panel title="Accuracy"><Notice>Accuracy was not calculated. {accuracy.reason}</Notice></Panel>
      )}
      {content.problem_files.length > 0 && (
        <Panel title="Files that could not be processed">
          <ul className="divide-y divide-line text-sm">
            {content.problem_files.slice(0, 50).map((file) => (
              <li key={file.image_name} className="py-2.5">
                <span className="font-medium break-all">{file.image_name}</span>
                <span className="block break-words text-muted">{file.error ?? label(file.status)}</span>
              </li>
            ))}
          </ul>
          {content.problem_files.length > 50 && <p className="mt-3 text-xs text-muted">Showing 50 of {content.problem_files.length}. The JSON report has the full list.</p>}
        </Panel>
      )}
      <Gallery report={report} content={content} />
    </>
  )
}

function Accuracy({ accuracy }: { accuracy: ReportContent['accuracy'] }) {
  const byMethod = accuracy.by_method ?? []
  const byQuality = accuracy.by_quality ?? []
  const comparisons = accuracy.comparisons ?? []
  const [method, setMethod] = useState(byMethod[0]?.preprocessing_method)
  const limit = rateLimit([...byMethod, ...byQuality].flatMap(({ metrics }) => [metrics.cer, metrics.wer]))
  const shown = byQuality.filter((group) => group.preprocessing_method === method)
  return (
    <>
      <Panel title="Accuracy by method" note={`Images with verified ground truth: ${accuracy.evaluated_images}`}>
        <div className="grid gap-6 lg:grid-cols-3">
          {RATES.map(([key, name, hint]) => (
            <BarPlot
              key={key} title={`${name}. ${hint}.`} horizontal max={key === 'exact' ? 1 : limit} format={(value) => percent(value)} series={[{ key, name }]}
              data={byMethod.map((group) => ({ name: label(group.preprocessing_method), ...rates(group) }))}
            />
          ))}
        </div>
      </Panel>
      {comparisons.length > 0 && (
        <Panel title="Original versus preprocessing" note="Each row uses only images read both ways.">
          <div className="grid gap-6 lg:grid-cols-3">
            {RATES.map(([key, name, hint]) => (
              <BarPlot
                key={key} title={`${name}. ${hint}.`} horizontal max={key === 'exact' ? 1 : limit} format={(value) => percent(value)}
                series={[{ key: 'original', name: 'Original' }, { key: 'processed', name: 'Preprocessed' }]}
                data={comparisons.map((item) => ({
                  name: `${label(item.preprocessing_method)} (${item.paired_images})`,
                  original: item.original[key === 'exact' ? 'exact_match_accuracy' : key],
                  processed: item.processed[key === 'exact' ? 'exact_match_accuracy' : key],
                }))}
              />
            ))}
          </div>
        </Panel>
      )}
      <Panel
        title="Accuracy by image quality" note="Small groups say little about performance in general."
        actions={
          <select aria-label="Method" className="field w-auto" value={method} onChange={(event) => setMethod(event.target.value)}>
            {byMethod.map(({ preprocessing_method: name }) => <option key={name} value={name}>{label(name)}</option>)}
          </select>
        }
      >
        <div className="overflow-x-auto">
          <table className="table w-full">
            <thead><tr><th>Quality</th><th>Images</th><th>Character error</th><th>Word error</th><th>Exact match</th></tr></thead>
            <tbody>
              {shown.map(({ quality_label: quality, metrics }) => (
                <tr key={quality}>
                  <td>{label(quality ?? 'n/a')}</td><td>{metrics.evaluated_images}</td><td>{percent(metrics.cer)}</td>
                  <td>{percent(metrics.wer)}</td><td>{percent(metrics.exact_match_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </>
  )
}

function Gallery({ report, content }: { report: Report; content: ReportContent }) {
  const [page, setPage] = useState(0)
  const { annotated, comparisons } = content.visualizations
  // A comparison already shows every method, so prefer it.
  const images = Object.entries(annotated).map(([name, files]) => ({ name, files: comparisons[name] ? [comparisons[name]] : files }))
  const pages = Math.ceil(images.length / GALLERY_SIZE)
  return (
    <Panel
      title="Annotated images" note={images.length ? `Images with text boxes: ${images.length}` : undefined}
      actions={pages > 1 && (
        <div className="flex items-center gap-2 text-sm">
          <button className="button" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
          <span>{page + 1} of {pages}</span>
          <button className="button" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button>
        </div>
      )}
    >
      {images.length === 0 ? <Empty>This report has no annotated images.</Empty> : (
        <div className="grid gap-4 lg:grid-cols-2">
          {images.slice(page * GALLERY_SIZE, (page + 1) * GALLERY_SIZE).map(({ name, files }) => files.map((file) => (
            <a key={file} href={api.reportFileUrl(report.report_id, file)} target="_blank" rel="noreferrer" className="block overflow-hidden rounded-md border border-line">
              <SignImage src={`${api.reportFileUrl(report.report_id, file)}?v=${encodeURIComponent(report.created_at ?? '')}`} alt={`Text boxes for ${name}`} />
            </a>
          )))}
        </div>
      )}
    </Panel>
  )
}

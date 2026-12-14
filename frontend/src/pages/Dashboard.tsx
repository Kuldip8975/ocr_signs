import { Link } from 'react-router-dom'
import { api } from '../api'
import { BarPlot } from '../components/charts'
import {
  Empty, ErrorNote, JobProgress, jobName, Loading, Notice, Page, Panel, Stat, Status,
} from '../components/ui'
import { jobActive, label, percent, seconds } from '../format'
import { useApi } from '../useApi'

export default function Dashboard() {
  const { data, error, reload } = useApi('dashboard', api.dashboard, (current) =>
    current?.recent_runs.some((job) => jobActive(job.status)) ? 3000 : 15000)

  return (
    <Page
      title="Dashboard"
      description="Totals for every batch on this computer. Single-image readings are not stored."
      actions={<Link className="button button-primary" to="/batch">New batch</Link>}
    >
      {error && <ErrorNote onRetry={reload}>{error}</ErrorNote>}
      {!data ? !error && <Loading /> : (
        <>
          {data.unreadable_runs.length > 0 && (
            <ErrorNote>
              These batches have damaged results and are not included: {data.unreadable_runs.join(', ')}
            </ErrorNote>
          )}
          <dl className="grid grid-cols-2 gap-3 lg:grid-cols-3">
            <Stat name="Images processed" value={data.processed} note={`Batches: ${data.runs}. Duplicates skipped: ${data.duplicates}`} />
            <Stat name="Text found" value={data.successful} note="The text may still be wrong" />
            <Stat name="Failed" value={data.failed} note="Could not be opened or read" />
            <Stat name="Unreadable" value={data.unreadable} note="No text found" />
            <Stat name="Average OCR time" value={seconds(data.average_ocr_seconds)} note="Per image and method" />
            <Stat
              name="Flagged for review" value={data.manual_review}
              note={<Link className="text-brand underline" to="/review">Open manual review</Link>}
            />
          </dl>
          <div className="grid gap-4 lg:grid-cols-2">
            <Panel title="Image quality" note="Measured before OCR">
              {Object.keys(data.quality_counts).length === 0
                ? <Empty>No images have been processed yet.</Empty>
                : (
                  <BarPlot
                    title="Images by quality" horizontal series={[{ key: 'images', name: 'Images' }]}
                    data={Object.entries(data.quality_counts).map(([name, images]) => ({ name: label(name), images }))}
                  />
                )}
            </Panel>
            <Panel title="Accuracy" note="Newest batch, compared with verified ground truth">
              {data.evaluation.status === 'CALCULATED' && data.evaluation.by_method ? (
                <>
                  <div className="overflow-x-auto">
                    <table className="table w-full">
                      <thead>
                        <tr><th>Method</th><th>Character error</th><th>Word error</th><th>Exact match</th></tr>
                      </thead>
                      <tbody>
                        {data.evaluation.by_method.map(({ preprocessing_method, metrics }) => (
                          <tr key={preprocessing_method}>
                            <td>{label(preprocessing_method)}</td>
                            <td>{percent(metrics.cer)}</td>
                            <td>{percent(metrics.wer)}</td>
                            <td>{percent(metrics.exact_match_accuracy)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="mt-3 text-xs text-muted">{data.evaluation.message}</p>
                </>
              ) : <Notice>{data.evaluation.message}</Notice>}
            </Panel>
          </div>
          <Panel title="Recent batches">
            {data.recent_runs.length === 0
              ? <Empty>No batches yet. Start one to see results here.</Empty>
              : (
                <ul className="divide-y divide-line">
                  {data.recent_runs.map((job) => (
                    <li key={job.job_id} className="grid items-center gap-x-4 gap-y-2 py-3 text-sm sm:grid-cols-[2fr_1fr_2fr]">
                      <Link className="hover:underline" to={`/batch?job=${encodeURIComponent(job.job_id)}`}>{jobName(job)}</Link>
                      <Status value={job.status} />
                      <div>
                        <JobProgress job={job} />
                        <p className="mt-1 text-xs text-muted">{job.total_files - job.pending_files} of {job.total_files} files</p>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
          </Panel>
        </>
      )}
    </Page>
  )
}

import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, type Job } from '../api'
import { FilePicker, isImage, MethodChecks } from '../components/inputs'
import {
  Empty, ErrorNote, JobProgress, jobName, Loading, Notice, Page, Panel, Status,
} from '../components/ui'
import { duration, jobActive, label, seconds } from '../format'
import { useApi } from '../useApi'

const megabytes = (files: File[]) => files.reduce((sum, file) => sum + file.size, 0) / 1024 / 1024

export default function Batch() {
  const [params, setParams] = useSearchParams()
  const jobs = useApi('jobs', api.jobs, (data) =>
    data?.some((job) => jobActive(job.status)) ? 1000 : 10000)
  const selected = jobs.data?.find((job) => job.job_id === params.get('job')) ?? jobs.data?.[0]
  const select = (jobId: string) => setParams({ job: jobId })

  return (
    <Page title="Batch processing" description="Read many images in the background. You can leave this page while a batch runs.">
      {jobs.error && <ErrorNote onRetry={jobs.reload}>{jobs.error}</ErrorNote>}
      <div className="grid items-start gap-4 lg:grid-cols-2">
        <NewBatch onStarted={(job) => { select(job.job_id); jobs.reload() }} />
        {selected
          ? <JobPanel key={selected.job_id} job={selected} onChange={jobs.reload} />
          : <Panel title="Progress">{!jobs.data && !jobs.error ? <Loading /> : <Empty>Start a batch to see its progress.</Empty>}</Panel>}
      </div>
      <Panel title="Processing history">
        {!jobs.data?.length ? <Empty>No batches yet.</Empty> : (
          <div className="overflow-x-auto">
            <table className="table w-full">
              <thead>
                <tr><th>Batch</th><th>Status</th><th>Files</th><th>Completed</th><th>Failed</th><th>Pending</th><th>Methods</th></tr>
              </thead>
              <tbody>
                {jobs.data.map((job) => (
                  <tr key={job.job_id} className={job === selected ? 'bg-raised' : ''}>
                    <td><button className="cursor-pointer text-left hover:underline" onClick={() => select(job.job_id)}>{jobName(job)}</button></td>
                    <td><Status value={job.status} /></td>
                    <td>{job.total_files}</td><td>{job.completed}</td><td>{job.failed}</td><td>{job.pending_files}</td>
                    <td>{job.preprocessing_methods.map(label).join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </Page>
  )
}

function NewBatch({ onStarted }: { onStarted: (job: Job) => void }) {
  const { data: health } = useApi('health', api.health)
  const [files, setFiles] = useState<File[]>([])
  const [ignored, setIgnored] = useState(0)
  const [methods, setMethods] = useState(['original'])
  const [duplicates, setDuplicates] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const limits = health?.limits
  const tooLarge = limits ? files.filter((file) => file.size > limits.max_upload_mb * 1024 * 1024) : []
  const problem =
    limits && files.length > limits.max_batch_files ? `Choose at most ${limits.max_batch_files} images at a time.`
      : limits && megabytes(files) > limits.max_batch_upload_mb ? `The images total more than ${limits.max_batch_upload_mb} MB. Split them into smaller batches.`
        : tooLarge.length ? `Larger than ${limits!.max_upload_mb} MB: ${tooLarge.slice(0, 3).map((file) => file.name).join(', ')}${tooLarge.length > 3 ? ` and ${tooLarge.length - 3} more` : ''}.`
          : null

  function choose(chosen: File[]) {
    const images = chosen.filter(isImage)
    setFiles(images)
    setIgnored(chosen.length - images.length)
    setError(images.length ? null : 'None of the chosen files is a supported image.')
  }

  async function start() {
    setBusy(true)
    setError(null)
    try {
      const job = await api.startBatch(files, methods, duplicates)
      setFiles([])
      setIgnored(0)
      onStarted(job)
    } catch (failure) {
      setError((failure as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel title="New batch">
      <div className="space-y-5">
        <FilePicker multiple disabled={busy} onFiles={choose} hint={limits ? `Up to ${limits.max_batch_files} images.` : ''} />
        {files.length > 0 && <p className="text-sm">Selected images: {files.length} ({megabytes(files).toFixed(1)} MB)</p>}
        {ignored > 0 && <Notice>Files ignored because they are not supported images: {ignored}</Notice>}
        <MethodChecks methods={health?.preprocessing_methods ?? ['original']} selected={methods} onChange={setMethods} />
        <label className="flex cursor-pointer items-center gap-2 text-sm">
          <input type="checkbox" className="size-4 accent-brand" checked={duplicates} onChange={(event) => setDuplicates(event.target.checked)} />
          Read identical images again instead of skipping them
        </label>
        {(problem || error) && <ErrorNote>{problem ?? error}</ErrorNote>}
        <button className="button button-primary w-full" disabled={busy || !files.length || !methods.length || !!problem} onClick={start}>
          {busy ? 'Copying images…' : 'Start processing'}
        </button>
        <p className="text-xs text-muted">Your originals are not changed. Copies are kept in data/uploads so a batch can be resumed and reviewed.</p>
      </div>
    </Panel>
  )
}

function JobPanel({ job, onChange }: { job: Job; onChange: () => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function act(action: (jobId: string) => Promise<Job>) {
    setBusy(true)
    setError(null)
    try {
      await action(job.job_id)
    } catch (problem) {
      setError((problem as Error).message)
    } finally {
      setBusy(false)
      onChange()
    }
  }

  const facts: [string, string | number][] = [
    ['Completed', job.completed], ['Pending', job.pending_files], ['Failed', job.failed],
    ['Duplicates skipped', job.duplicates], ['Average per image', seconds(job.average_seconds_per_image)],
    ['Time left', jobActive(job.status) && job.estimated_seconds_left ? `About ${duration(job.estimated_seconds_left)}` : 'n/a'],
  ]
  return (
    <Panel title={jobName(job)} note={job.preprocessing_methods.map(label).join(', ')} actions={<span role="status" className="text-sm"><Status value={job.status} /></span>}>
      <div className="space-y-5">
        <div>
          <JobProgress job={job} />
          <p className="mt-2 text-sm text-muted">{job.total_files - job.pending_files} of {job.total_files} files ({job.percent}%)</p>
        </div>
        <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-3">
          {facts.map(([name, value]) => (
            <div key={name}><dt className="text-muted">{name}</dt><dd className="mt-0.5 text-lg font-medium">{value}</dd></div>
          ))}
        </dl>
        {job.error && <ErrorNote>{job.error}</ErrorNote>}
        {error && <ErrorNote>{error}</ErrorNote>}
        {job.source === 'command_line' && <Notice>This batch was started on the command line, so it is controlled there.</Notice>}
        {job.status === 'STOPPING' && <Notice>Stopping after the current image. Finished results are kept.</Notice>}
        <div className="flex flex-wrap gap-2">
          {job.can_stop && <button className="button" disabled={busy} onClick={() => act(api.stopJob)}>Stop</button>}
          {job.can_resume && (
            <button className="button button-primary" disabled={busy} onClick={() => act(api.resumeJob)}>
              {job.pending_files > 0 ? 'Resume' : 'Retry failed files'}
            </button>
          )}
          {!jobActive(job.status) && job.completed + job.failed > 0 && (
            <>
              <Link className="button" to={`/reports?batch=${encodeURIComponent(job.job_id)}`}>Report</Link>
              <Link className="button" to={`/review?batch=${encodeURIComponent(job.job_id)}`}>Manual review</Link>
            </>
          )}
        </div>
      </div>
    </Panel>
  )
}

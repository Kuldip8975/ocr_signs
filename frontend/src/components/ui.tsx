import type { ReactNode } from 'react'
import type { Job } from '../api'
import { dateTime, label } from '../format'

export function Page({ title, description, actions, children }: {
  title: string
  description: string
  actions?: ReactNode
  children: ReactNode
}) {
  return (
    <div className="mx-auto max-w-7xl space-y-6 p-4 sm:p-6 lg:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">{description}</p>
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  )
}

export function Panel({ title, note, actions, children }: {
  title?: string
  note?: ReactNode
  actions?: ReactNode
  children: ReactNode
}) {
  return (
    <section className="min-w-0 rounded-lg border border-line bg-panel p-4 sm:p-5">
      {(title || actions) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <h2 className="font-medium break-words">{title}</h2>
            {note && <p className="mt-0.5 text-xs text-muted">{note}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

export function Stat({ name, value, note }: { name: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-panel p-4">
      <dt className="text-sm text-muted">{name}</dt>
      <dd className="mt-1 text-2xl font-semibold">{value}</dd>
      {note && <dd className="mt-1 text-xs text-muted">{note}</dd>}
    </div>
  )
}

export function Loading({ children = 'Loading…' }: { children?: ReactNode }) {
  return (
    <p role="status" className="flex items-center gap-3 py-6 text-sm text-muted">
      <span className="size-4 shrink-0 animate-spin rounded-full border-2 border-line border-t-brand motion-reduce:animate-none" />
      {children}
    </p>
  )
}

export function ErrorNote({ children, onRetry }: { children: ReactNode; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-critical/60 bg-critical/10 px-4 py-3 text-sm">
      <span className="min-w-0 break-words"><strong>Error: </strong>{children}</span>
      {onRetry && <button className="button" onClick={onRetry}>Try again</button>}
    </div>
  )
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-md border border-line bg-raised px-4 py-3 text-sm text-muted">{children}</div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="py-8 text-center text-sm text-muted">{children}</p>
}

const TONES = {
  good: ['●', 'text-good'],
  busy: ['◐', 'text-brand'],
  warning: ['▲', 'text-warning'],
  critical: ['✕', 'text-critical'],
  neutral: ['○', 'text-muted'],
} as const

const STATUSES: Record<string, [string, keyof typeof TONES]> = {
  QUEUED: ['Waiting', 'neutral'],
  RUNNING: ['Processing', 'busy'],
  STOPPING: ['Stopping', 'busy'],
  INTERRUPTED: ['Stopped', 'warning'],
  ABORTED: ['Stopped by an error', 'critical'],
  COMPLETED: ['Finished', 'good'],
  BUILDING: ['Building', 'busy'],
  READY: ['Ready', 'good'],
  FAILED: ['Failed', 'critical'],
}

/** Status is always written out, so it never depends on colour alone. */
export function Status({ value }: { value: string }) {
  const [text, tone] = STATUSES[value] ?? [label(value), 'neutral' as const]
  const [icon, color] = TONES[tone]
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span aria-hidden className={`text-xs ${color}`}>{icon}</span>{text}
    </span>
  )
}

export const JobProgress = ({ job }: { job: Job }) =>
  <ProgressBar value={job.percent} name="Batch progress" />

export function ProgressBar({ value, name }: { value: number; name: string }) {
  return (
    <div
      role="progressbar" aria-label={name}
      aria-valuenow={value} aria-valuemin={0} aria-valuemax={100}
      className="h-2 overflow-hidden rounded-full bg-raised"
    >
      <div className="h-full bg-brand" style={{ width: `${value}%` }} />
    </div>
  )
}

export const jobName = (job: Pick<Job, 'job_id' | 'source' | 'created_at'>) =>
  job.source === 'web' ? `Batch, ${dateTime(job.created_at)}` : `${job.job_id} (command line)`

import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api, type ImageFilter, type SignClass, type SignDecision, type SignImageItem, type SignsData } from '../api'
import { SignImage } from '../components/SignImage'
import { Empty, ErrorNote, Loading, Notice, Page, Panel, ProgressBar, Stat, Status } from '../components/ui'
import { duration, percent } from '../format'
import { useApi } from '../useApi'

const PAGE_SIZE = 60
const count = (value: number) => value.toLocaleString('en-IN')
const running = (data: SignsData | null) => data?.status === 'RUNNING' || data?.status === 'STOPPING'
/** A person's decision counts before the suggestion. */
const result = (item: SignClass) => item.decision ?? item.suggestion

const RESULTS = {
  OCR: ['●', 'text-good', 'OCR'],
  CHECK: ['▲', 'text-warning', 'Check by eye'],
  'NO OCR': ['○', 'text-muted', 'No OCR'],
} as const

const GROUPS = [
  ['all', 'All classes'], ['OCR', 'OCR classes'], ['CHECK', 'Check by eye'], ['NO OCR', 'No OCR'], ['waiting', 'Not read yet'],
] as const

const FILTERS: [ImageFilter, string][] = [
  ['all', 'All images'], ['text', 'Text found'], ['no_text', 'No text found'], ['pending', 'Not read yet'], ['failed', 'Could not be read'],
]

export default function Signs() {
  const [params] = useSearchParams()
  const { data, error, reload } = useApi('signs', api.signs, (current) => running(current) ? 2000 : 15000)

  if (!data) {
    return (
      <Page title="Sign classes" description="">
        {error ? <ErrorNote onRetry={reload}>{error}</ErrorNote> : <Loading>Opening the dataset…</Loading>}
      </Page>
    )
  }
  if (!data.configured) {
    return (
      <Page title="Sign classes" description="Every class folder of a sign dataset, its images, and the text in them.">
        <Panel><Empty>No dataset is connected. On Ubuntu, start the application with: bash scripts/start_app.sh "/path/to/sorted"</Empty></Panel>
      </Page>
    )
  }
  const className = params.get('class')
  return className === null
    ? <Overview data={data} error={error} onChange={reload} />
    : <Gallery key={className} className={className} data={data} onChange={reload} />
}

function Overview({ data, error, onChange }: { data: SignsData; error: string | null; onChange: () => void }) {
  const [params, setParams] = useSearchParams()
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const group = params.get('group') ?? 'all'
  const inGroup = (item: SignClass, name: string) =>
    name === 'all' || (result(item) ?? 'waiting') === name
  const shown = data.classes.filter((item) => inGroup(item, group))
  const decided = data.classes.filter((item) => item.decision).length
  const progress = data.images ? Math.floor((100 * data.read) / data.images) : 0

  async function act(action: () => Promise<unknown>) {
    setBusy(true)
    setProblem(null)
    try {
      await action()
    } catch (failure) {
      setProblem((failure as Error).message)
    } finally {
      setBusy(false)
      onChange()
    }
  }

  return (
    <Page
      title="Sign classes"
      description={`Every class in the "${data.dataset}" folder, and whether its signs contain text that needs OCR.`}
      actions={(
        <>
          <a className="button" href={api.signsExportUrl('classes')} download>Class list (CSV)</a>
          <a className="button" href={api.signsExportUrl('images')} download>Text of all images (CSV)</a>
        </>
      )}
    >
      {error && <ErrorNote onRetry={onChange}>{error}</ErrorNote>}
      {!data.dataset_found && <ErrorNote>The dataset folder was not found. Check the path given at startup.</ErrorNote>}
      <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat name="Classes" value={data.classes.length} note={`Final decision made: ${decided}`} />
        <Stat name="Images" value={count(data.images)} note={`Read: ${count(data.read)}`} />
        <Stat name="Images with text" value={count(data.with_text)} note={`Of ${count(data.read)} read. Could not be read: ${count(data.failed)}`} />
        <Stat name="OCR classes" value={data.classes.filter((item) => result(item) === 'OCR').length} note={running(data) || data.read < data.images ? 'So far' : 'Suggested or decided'} />
      </dl>

      <Panel title="Reading all images" actions={<span role="status" className="text-sm"><Status value={data.status} /></span>}>
        <div className="space-y-4">
          <div>
            <ProgressBar value={progress} name="Images read" />
            <p className="mt-2 text-sm text-muted">
              {count(data.read)} of {count(data.images)} images ({progress}%)
              {data.seconds_left !== null && `. About ${duration(data.seconds_left)} left`}
            </p>
          </div>
          {data.status === 'STOPPING' && <Notice>Stopping. This can take up to a minute. Finished results are kept.</Notice>}
          {data.status === 'RUNNING' && data.preparing && <Notice>Preparing the images. The first result takes a little longer.</Notice>}
          {(problem ?? data.error) && <ErrorNote>{problem ?? data.error}</ErrorNote>}
          <div className="flex flex-wrap items-center gap-3">
            {running(data)
              ? <button className="button" disabled={busy || data.status === 'STOPPING'} onClick={() => act(api.stopSigns)}>Stop</button>
              : (data.read < data.images || data.failed > 0) && (
                <button className="button button-primary" disabled={busy || !data.images} onClick={() => act(() => api.startSigns())}>
                  {data.read === data.images ? 'Retry failed images' : data.read ? 'Continue reading' : 'Read all images'}
                </button>
              )}
            <p className="text-xs text-muted">{data.first ? `${data.first} is read first, then the other classes.` : 'All classes are read in turn.'} You can stop at any time and continue later. Original images are never changed.</p>
          </div>
        </div>
      </Panel>

      <Panel
        title="Classes"
        note="OCR: text in at least 50% of the images read. Check by eye: 10% to 50%. These are suggestions; your final decision replaces them."
        actions={<button className="button" onClick={() => setParams({ class: '' })}>Browse all images</button>}
      >
        <div role="group" aria-label="Show classes" className="mb-4 flex flex-wrap gap-2">
          {GROUPS.map(([name, title]) => (
            <button
              key={name} aria-pressed={group === name} className={`button ${group === name ? 'button-primary' : ''}`}
              onClick={() => setParams(name === 'all' ? {} : { group: name }, { replace: true })}
            >
              {title} ({data.classes.filter((item) => inGroup(item, name)).length})
            </button>
          ))}
        </div>
        {shown.length === 0 ? <Empty>No classes in this group.</Empty> : (
          <div className="overflow-x-auto">
            <table className="table w-full">
              <thead>
                <tr><th>Example</th><th>Class</th><th>Images</th><th>Read</th><th>With text</th><th>Suggestion</th><th>Final decision</th></tr>
              </thead>
              <tbody>
                {shown.map((item) => (
                  <tr key={item.name}>
                    <td className="w-24">
                      {item.example && <img src={api.signImageUrl(item.example, 160)} alt="" loading="lazy" className="h-12 w-20 object-contain" />}
                    </td>
                    <td>
                      <button className="cursor-pointer text-left font-medium text-brand hover:underline" onClick={() => setParams({ class: item.name })}>{item.name}</button>
                    </td>
                    <td>{count(item.images)}</td>
                    <td>{count(item.read)}</td>
                    <td>{count(item.with_text)} <span className="text-muted">({item.read > item.failed ? percent(item.with_text / (item.read - item.failed), 0) : 'n/a'})</span></td>
                    <td><Result value={item.suggestion} /></td>
                    <td><Decision item={item} onChange={(decision) => act(() => api.decideClass(item.name, decision))} /></td>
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

function Result({ value }: { value: SignClass['suggestion'] }) {
  if (!value) return <span className="text-muted">Not read yet</span>
  const [icon, color, text] = RESULTS[value]
  return <span className="whitespace-nowrap"><span aria-hidden className={`mr-1.5 text-xs ${color}`}>{icon}</span>{text}</span>
}

function Decision({ item, onChange }: { item: SignClass; onChange: (decision: SignDecision | null) => void }) {
  return (
    <select
      className="field min-w-36" aria-label={`Final decision for ${item.name}`} value={item.decision ?? ''}
      onChange={(event) => onChange((event.target.value || null) as SignDecision | null)}
    >
      <option value="">Not decided</option>
      <option value="OCR">OCR</option>
      <option value="NO OCR">No OCR</option>
    </select>
  )
}

function Gallery({ className, data, onChange }: { className: string; data: SignsData; onChange: () => void }) {
  const [params, setParams] = useSearchParams()
  const [search, setSearch] = useState(params.get('search') ?? '')
  const [opened, setOpened] = useState<number | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const show = (FILTERS.find(([name]) => name === params.get('show'))?.[0]) ?? 'all'
  const offset = Math.max(0, Number(params.get('offset')) || 0)
  const query = params.get('search') ?? ''
  const item = data.classes.find(({ name }) => name === className)
  const { data: page, error, reload } = useApi(`signs ${className} ${show} ${query} ${offset}`, (signal) =>
    api.signImages({ class_name: className, show, search: query, offset, limit: PAGE_SIZE }, signal),
  () => running(data) ? 5000 : null)

  const first = running(data) && data.first === className

  function go(changes: Record<string, string>) {
    setOpened(null)
    setParams({ class: className, show, search: query, offset: '0', ...changes })
  }
  async function act(action: () => Promise<unknown>) {
    setProblem(null)
    try {
      await action()
    } catch (failure) {
      setProblem((failure as Error).message)
    }
    onChange()
  }

  return (
    <Page
      title={className || 'All images'}
      description={item
        ? `${count(item.images)} images. Read: ${count(item.read)}. With text: ${count(item.with_text)}.`
        : `${count(data.images)} images in ${data.classes.length} classes. Read: ${count(data.read)}.`}
      actions={<button className="button" onClick={() => setParams({})}>Back to classes</button>}
    >
      <Panel>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="text-sm">
            <span className="mb-1.5 block text-muted">Class</span>
            <select className="field" value={className} onChange={(event) => setParams({ class: event.target.value, show })}>
              <option value="">All classes</option>
              {data.classes.map(({ name }) => <option key={name} value={name}>{name}</option>)}
            </select>
          </label>
          <label className="text-sm">
            <span className="mb-1.5 block text-muted">Show</span>
            <select className="field" value={show} onChange={(event) => go({ show: event.target.value })}>
              {FILTERS.map(([name, title]) => <option key={name} value={name}>{title}</option>)}
            </select>
          </label>
          <form className="text-sm" onSubmit={(event) => { event.preventDefault(); go({ search }) }}>
            <label>
              <span className="mb-1.5 block text-muted">Search text or file name</span>
              <input type="search" className="field" maxLength={100} value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Press Enter to search" />
            </label>
          </form>
          {item && (
            <div className="text-sm">
              <span className="mb-1.5 flex justify-between text-muted"><span>Final decision</span><span>Suggested: <Result value={item.suggestion} /></span></span>
              <Decision item={item} onChange={(decision) => act(() => api.decideClass(className, decision))} />
            </div>
          )}
        </div>
      </Panel>
      {item && item.read < item.images && (
        <Panel
          title={first ? 'Reading this class now' : 'This class is not completely read'}
          actions={!first && <button className="button button-primary" disabled={data.status === 'STOPPING'} onClick={() => act(() => api.startSigns(className))}>Read this class now</button>}
        >
          <ProgressBar value={Math.floor((100 * item.read) / item.images)} name="Images of this class read" />
          <p className="mt-2 text-sm text-muted">
            {count(item.read)} of {count(item.images)} images
            {first && data.seconds_per_image !== null && `. About ${duration(data.seconds_per_image * (item.images - item.read))} left`}
          </p>
        </Panel>
      )}
      {problem && <ErrorNote>{problem}</ErrorNote>}
      {error && <ErrorNote onRetry={reload}>{error}</ErrorNote>}
      {!page ? !error && <Loading /> : page.total === 0 ? <Panel><Empty>No images match.</Empty></Panel> : (
        <>
          <Pager offset={offset} total={page.total} onGo={(next) => go({ offset: String(next) })} />
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-6">
            {page.items.map((image, index) => (
              <li key={image.name}>
                <button
                  className="flex h-full w-full cursor-pointer flex-col overflow-hidden rounded-lg border border-line bg-panel text-left hover:border-muted"
                  onClick={() => setOpened(index)}
                >
                  <img src={api.signImageUrl(image.name, 320)} alt={image.name} loading="lazy" className="h-32 w-full bg-page object-contain" />
                  <span className="block w-full p-2.5 text-sm">
                    <span className="line-clamp-2 break-words"><ImageText image={image} /></span>
                    {!className && <span className="mt-1 block truncate text-xs text-muted">{image.class_name}</span>}
                  </span>
                </button>
              </li>
            ))}
          </ul>
          <Pager offset={offset} total={page.total} onGo={(next) => { go({ offset: String(next) }); window.scrollTo(0, 0) }} />
          {opened !== null && page.items[opened] && (
            <Detail
              key={page.items[opened].name} name={page.items[opened].name} onClose={() => setOpened(null)}
              onPrevious={opened > 0 ? () => setOpened(opened - 1) : null}
              onNext={opened < page.items.length - 1 ? () => setOpened(opened + 1) : null}
            />
          )}
        </>
      )}
    </Page>
  )
}

function ImageText({ image }: { image: SignImageItem }) {
  if (image.state === 'pending') return <span className="text-muted">Not read yet</span>
  if (image.state === 'failed') return <span className="text-critical">Could not be read</span>
  if (!image.text) return <span className="text-muted">No text found</span>
  return image.state === 'text' ? image.text : <span className="text-muted">Unsure: {image.text}</span>
}

function Pager({ offset, total, onGo }: { offset: number; total: number; onGo: (offset: number) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <button className="button" disabled={offset === 0} onClick={() => onGo(Math.max(0, offset - PAGE_SIZE))}>Previous</button>
      <span>{count(Math.min(offset + 1, total))}–{count(Math.min(offset + PAGE_SIZE, total))} of {count(total)}</span>
      <button className="button" disabled={offset + PAGE_SIZE >= total} onClick={() => onGo(offset + PAGE_SIZE)}>Next</button>
    </div>
  )
}

function Detail({ name, onClose, onPrevious, onNext }: {
  name: string
  onClose: () => void
  onPrevious: (() => void) | null
  onNext: (() => void) | null
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const { data, error, reload } = useApi(`sign ${name}`, (signal) => api.signDetail(name, signal))
  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])

  return (
    <dialog
      ref={dialog} aria-label={name} onCancel={onClose}
      className="m-auto max-h-[92vh] w-[min(56rem,94vw)] overflow-y-auto rounded-lg border border-line bg-panel p-5 text-ink backdrop:bg-black/70"
    >
      <div className="space-y-4">
        <div className="flex items-start justify-between gap-4">
          <h2 className="min-w-0 text-sm font-medium break-all">{name}</h2>
          <button className="button" onClick={onClose}>Close</button>
        </div>
        <SignImage src={api.signImageUrl(name, 1200)} alt={name} regions={data?.regions} width={data?.processed_width} height={data?.processed_height} />
        {error && <ErrorNote onRetry={reload}>{error}</ErrorNote>}
        {!data ? !error && <Loading /> : (
          <>
            <p className="text-lg"><ImageText image={data} /></p>
            {data.error && <Notice>{data.error}</Notice>}
            {data.regions.length > 0 && (
              <table className="table w-full">
                <thead><tr><th>Box</th><th>Text read by OCR</th><th>OCR confidence</th></tr></thead>
                <tbody>
                  {data.regions.map((region, index) => (
                    <tr key={index}><td>{index + 1}</td><td>{region.text}</td><td>{percent(region.confidence)}</td></tr>
                  ))}
                </tbody>
              </table>
            )}
            <p className="text-xs text-muted">Confidence is the OCR engine's own score. It is not accuracy.</p>
          </>
        )}
        <div className="flex gap-2">
          <button className="button" disabled={!onPrevious} onClick={() => onPrevious?.()}>Previous image</button>
          <button className="button" disabled={!onNext} onClick={() => onNext?.()}>Next image</button>
        </div>
      </div>
    </dialog>
  )
}

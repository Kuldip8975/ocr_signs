import { useEffect, useState } from 'react'
import { api, type SingleResult } from '../api'
import { FilePicker, isImage, MethodSelect } from '../components/inputs'
import { SignImage } from '../components/SignImage'
import { Empty, ErrorNote, Loading, Notice, Page, Panel } from '../components/ui'
import { label, percent, seconds } from '../format'
import { useApi } from '../useApi'

function save(name: string, type: string, content: string) {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function downloadJson(result: SingleResult) {
  const { original_preview: _original, processed_preview: _processed, ...data } = result
  save(`${result.image_name}.ocr.json`, 'application/json', JSON.stringify(data, null, 2))
}

export default function SingleImage() {
  const { data: health, error: healthError, reload } = useApi('health', api.health)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [method, setMethod] = useState('original')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<SingleResult | null>(null)

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function choose([chosen]: File[]) {
    const limit = health?.limits.max_upload_mb
    setResult(null)
    setFile(null)
    if (!isImage(chosen)) setError(`${chosen.name} is not a supported image type.`)
    else if (limit && chosen.size > limit * 1024 * 1024) setError(`${chosen.name} is larger than ${limit} MB.`)
    else {
      setError(null)
      setFile(chosen)
    }
  }

  async function run() {
    if (!file) return
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await api.readImage(file, method))
    } catch (problem) {
      setError((problem as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Page title="Single image" description="Read one sign. The image stays on this computer and its upload is deleted after reading.">
      {healthError && <ErrorNote onRetry={reload}>{healthError}</ErrorNote>}
      <div className="grid items-start gap-4 lg:grid-cols-[20rem_minmax(0,1fr)]">
        <Panel title="Image">
          <div className="space-y-4">
            <FilePicker disabled={busy} onFiles={choose} hint={`Up to ${health?.limits.max_upload_mb ?? 20} MB.`} />
            {file && <p className="text-sm break-all">{file.name}</p>}
            <MethodSelect methods={health?.preprocessing_methods ?? ['original']} value={method} onChange={setMethod} disabled={busy} />
            <button className="button button-primary w-full" disabled={!file || busy} onClick={run}>
              {busy ? 'Reading…' : 'Read text'}
            </button>
          </div>
        </Panel>
        <div className="min-w-0 space-y-4">
          {error && <ErrorNote>{error}</ErrorNote>}
          {busy && (
            <Panel>
              <Loading>
                {health && !health.ocr_engine.loaded
                  ? 'Reading the image. The first reading also loads the OCR model, which can take a minute.'
                  : health?.active_job
                    ? 'Reading the image. A batch is running, so this waits its turn.'
                    : 'Reading the image…'}
              </Loading>
            </Panel>
          )}
          {!result && (
            <Panel title="Original image">
              {file && preview
                ? <SignImage src={preview} alt={`Original ${file.name}`} />
                : <Empty>Choose an image to begin.</Empty>}
            </Panel>
          )}
          {result && <Result result={result} />}
        </div>
      </div>
    </Page>
  )
}

function Result({ result }: { result: SingleResult }) {
  const { quality } = result
  return (
    <>
      <Panel
        title="Extracted text"
        note={`${label(result.preprocessing_method)}, read in ${seconds(result.processing_time_seconds)}`}
        actions={
          <div className="flex gap-2">
            <button className="button" onClick={() => downloadJson(result)}>Download JSON</button>
            <button className="button" disabled={!result.text} onClick={() => save(`${result.image_name}.txt`, 'text/plain', result.text)}>Download text</button>
          </div>
        }
      >
        {result.text
          ? <p className="text-2xl font-semibold break-words whitespace-pre-wrap">{result.text}</p>
          : <Notice>No text was found in this image.</Notice>}
        {result.regions.length > 0 && (
          <div className="mt-5 overflow-x-auto">
            <table className="table w-full">
              <thead><tr><th>Box</th><th>Text</th><th>Confidence</th></tr></thead>
              <tbody>
                {result.regions.map((region, index) => (
                  <tr key={index}><td>{index + 1}</td><td>{region.text}</td><td>{percent(region.confidence)}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="mt-3 text-xs text-muted">Confidence is the OCR engine's own score. It is not accuracy.</p>
          </div>
        )}
      </Panel>
      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="Original image">
          <SignImage src={result.original_preview} alt={`Original ${result.image_name}`} />
        </Panel>
        <Panel title="Detected text boxes" note="Drawn on the image that OCR read">
          <SignImage
            src={result.processed_preview} alt={`${result.image_name} with ${result.regions.length} text boxes`}
            regions={result.regions} width={result.processed_width} height={result.processed_height}
          />
        </Panel>
      </div>
      <Panel title="Image quality" note="Measured on the original image">
        <dl className="grid grid-cols-2 gap-4 text-sm sm:grid-cols-3">
          {[
            ['Rating', label(quality.label)],
            ['Issues', quality.issues.map(label).join(', ') || 'None'],
            ['Size', `${quality.width} × ${quality.height} px`],
            ['Brightness', quality.brightness.toFixed(1)],
            ['Contrast', quality.contrast.toFixed(1)],
            ['Sharpness', quality.blur_score.toFixed(1)],
          ].map(([name, value]) => (
            <div key={name}><dt className="text-muted">{name}</dt><dd className="mt-0.5 font-medium">{value}</dd></div>
          ))}
        </dl>
      </Panel>
    </>
  )
}

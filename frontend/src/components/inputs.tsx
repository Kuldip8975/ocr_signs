import { useRef, useState, type DragEvent } from 'react'
import { label } from '../format'

export const IMAGE_TYPES = ['.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp']

export const isImage = (file: File) =>
  IMAGE_TYPES.some((type) => file.name.toLowerCase().endsWith(type))

export function FilePicker({ multiple = false, disabled = false, hint, onFiles }: {
  multiple?: boolean
  disabled?: boolean
  hint: string
  onFiles: (files: File[]) => void
}) {
  const files = useRef<HTMLInputElement>(null)
  const folder = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  function choose(list: FileList | null) {
    const chosen = Array.from(list ?? [])
    if (chosen.length) onFiles(multiple ? chosen : chosen.slice(0, 1))
  }
  function drop(event: DragEvent) {
    event.preventDefault()
    setDragging(false)
    if (!disabled) choose(event.dataTransfer.files)
  }
  return (
    <div
      onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)} onDrop={drop}
      className={`rounded-md border border-dashed p-5 text-center ${dragging ? 'border-brand bg-raised' : 'border-line'}`}
    >
      <div className="flex flex-wrap justify-center gap-2">
        <button type="button" className="button" disabled={disabled} onClick={() => files.current?.click()}>
          {multiple ? 'Choose images' : 'Choose image'}
        </button>
        {multiple && (
          <button type="button" className="button" disabled={disabled} onClick={() => folder.current?.click()}>
            Choose folder
          </button>
        )}
      </div>
      <p className="mt-3 text-xs text-muted">Or drop {multiple ? 'images' : 'an image'} here. {hint}</p>
      <input
        ref={files} type="file" hidden multiple={multiple} accept={IMAGE_TYPES.join(',')}
        aria-label={multiple ? 'Image files' : 'Image file'}
        onChange={(event) => { choose(event.target.files); event.target.value = '' }}
      />
      {multiple && (
        <input
          ref={folder} type="file" hidden multiple aria-label="Image folder"
          {...{ webkitdirectory: '' }}
          onChange={(event) => { choose(event.target.files); event.target.value = '' }}
        />
      )}
    </div>
  )
}

export function MethodSelect({ methods, value, onChange, disabled }: {
  methods: string[]
  value: string
  onChange: (method: string) => void
  disabled?: boolean
}) {
  return (
    <label className="block text-sm">
      <span className="mb-1.5 block text-muted">Preprocessing</span>
      <select className="field" value={value} disabled={disabled} onChange={(event) => onChange(event.target.value)}>
        {methods.map((method) => <option key={method} value={method}>{label(method)}</option>)}
      </select>
    </label>
  )
}

export function MethodChecks({ methods, selected, onChange }: {
  methods: string[]
  selected: string[]
  onChange: (methods: string[]) => void
}) {
  return (
    <fieldset>
      <legend className="mb-2 text-sm text-muted">
        Preprocessing. Every image is read once for each method you select.
      </legend>
      <div className="grid grid-cols-2 gap-2">
        {methods.map((method) => (
          <label key={method} className="flex cursor-pointer items-center gap-2 text-sm">
            <input
              type="checkbox" className="size-4 accent-brand" checked={selected.includes(method)}
              onChange={(event) => onChange(methods.filter((item) =>
                item === method ? event.target.checked : selected.includes(item)))}
            />
            {label(method)}
          </label>
        ))}
      </div>
    </fieldset>
  )
}

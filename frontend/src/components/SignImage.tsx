import { useState } from 'react'
import type { Region } from '../api'

/** An image with optional numbered text boxes, given in processed-image pixels. */
export function SignImage({ src, alt, regions = [], width, height }: {
  src: string
  alt: string
  regions?: Region[]
  width?: number | null
  height?: number | null
}) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null)
  if (failedSrc === src) {
    return (
      <p className="rounded-md border border-line bg-page p-6 text-center text-sm text-muted">
        This image cannot be shown. It may be damaged, moved, changed since OCR, or outside the project's data folder.
      </p>
    )
  }
  const size = width && height ? Math.max(width, height) : 0
  return (
    <div className="flex justify-center rounded-md bg-page">
      <div className="relative">
        <img
          src={src} alt={alt} loading="lazy" onError={() => setFailedSrc(src)}
          className="block max-h-[28rem] max-w-full"
        />
        {size > 0 && (
          <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden className="absolute inset-0 size-full">
            {regions.map(({ bounding_box: box }, index) => {
              if (!box) return null
              const left = Math.min(...box.map(([x]) => x))
              const top = Math.min(...box.map(([, y]) => y))
              const badge = size / 28
              const x = Math.max(0, Math.min(left, width! - badge))
              const y = Math.max(0, top - badge)
              return (
                <g key={index}>
                  <polygon points={box.join(' ')} fill="none" stroke="#fff" strokeWidth={5} vectorEffect="non-scaling-stroke" />
                  <polygon points={box.join(' ')} fill="none" stroke="#257de0" strokeWidth={2.5} vectorEffect="non-scaling-stroke" />
                  <rect x={x} y={y} width={badge} height={badge} fill="#1f6fcb" />
                  <text x={x + badge / 2} y={y + badge * 0.76} fontSize={badge * 0.75} textAnchor="middle" fill="#fff">{index + 1}</text>
                </g>
              )
            })}
          </svg>
        )}
      </div>
    </div>
  )
}

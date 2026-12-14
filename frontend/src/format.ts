export const percent = (value: number | null | undefined, digits = 1) =>
  value == null ? 'n/a' : `${(value * 100).toFixed(digits)}%`

export const seconds = (value: number | null | undefined) =>
  value == null ? 'n/a' : value < 10 ? `${value.toFixed(2)} s` : duration(value)

export function duration(value: number): string {
  const total = Math.round(value)
  if (total < 60) return `${total} s`
  if (total < 3600) return `${Math.floor(total / 60)} min ${total % 60} s`
  return `${Math.floor(total / 3600)} h ${Math.floor((total % 3600) / 60)} min`
}

export const dateTime = (value: string | null) =>
  value
    ? new Date(value).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
    : 'n/a'

/** LOW_RESOLUTION or adaptive_threshold -> Low resolution, Adaptive threshold. */
export function label(value: string): string {
  if (value.toLowerCase() === 'clahe') return 'CLAHE'
  const words = value.replaceAll('_', ' ').toLowerCase()
  return words.charAt(0).toUpperCase() + words.slice(1)
}

export const jobActive = (status: string) =>
  ['QUEUED', 'RUNNING', 'STOPPING'].includes(status)

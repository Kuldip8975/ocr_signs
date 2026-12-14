import { useCallback, useEffect, useRef, useState } from 'react'

interface State<T> {
  key: string
  data: T | null
  error: string | null
}

/**
 * Load data, and load it again after `interval(data)` milliseconds if that is not null.
 * `key` identifies what is loaded: data for an earlier key is never returned.
 */
export function useApi<T>(
  key: string,
  load: (signal: AbortSignal) => Promise<T>,
  interval: (data: T | null) => number | null = () => null,
) {
  const [state, setState] = useState<State<T>>({ key, data: null, error: null })
  const [version, setVersion] = useState(0)
  const latest = useRef({ load, interval })

  useEffect(() => {
    latest.current = { load, interval }
  })

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    let current: T | null = null
    async function run() {
      try {
        current = await latest.current.load(controller.signal)
        if (controller.signal.aborted) return
        setState({ key, data: current, error: null })
      } catch (error) {
        if (controller.signal.aborted) return
        const message = error instanceof Error ? error.message : String(error)
        // Keep showing the last good data next to the error.
        setState((previous) => ({
          key, data: previous.key === key ? previous.data : null, error: message,
        }))
      }
      const delay = latest.current.interval(current)
      if (delay !== null) timer = setTimeout(run, delay)
    }
    void run()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [key, version])

  const reload = useCallback(() => setVersion((value) => value + 1), [])
  const current = state.key === key
  return { data: current ? state.data : null, error: current ? state.error : null, reload }
}

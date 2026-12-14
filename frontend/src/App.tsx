import { useEffect } from 'react'
import { NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { api } from './api'
import { Empty, Page } from './components/ui'
import Batch from './pages/Batch'
import Dashboard from './pages/Dashboard'
import Reports from './pages/Reports'
import Review from './pages/Review'
import Signs from './pages/Signs'
import SingleImage from './pages/SingleImage'
import { useApi } from './useApi'

const PAGES = [
  ['/', 'Dashboard'],
  ['/signs', 'Sign classes'],
  ['/single', 'Single image'],
  ['/batch', 'Batch processing'],
  ['/reports', 'Reports'],
  ['/review', 'Manual review'],
] as const

export default function App() {
  const { data: health, error } = useApi('health', api.health, () => 10000)
  const { pathname } = useLocation()
  useEffect(() => {
    const name = PAGES.find(([path]) => path === pathname)?.[1]
    document.title = name ? `${name} | RoadSign-OCR` : 'RoadSign-OCR'
    window.scrollTo(0, 0)
  }, [pathname])

  return (
    <div className="min-h-screen md:grid md:grid-cols-[15rem_minmax(0,1fr)]">
      <aside className="border-b border-line bg-panel md:sticky md:top-0 md:flex md:h-screen md:flex-col md:border-r md:border-b-0">
        <p className="px-5 pt-4 text-lg font-semibold md:py-6">RoadSign-OCR</p>
        <nav aria-label="Main" className="flex gap-1 overflow-x-auto p-3 md:flex-col">
          {PAGES.map(([path, name]) => (
            <NavLink
              key={path} to={path} end
              className={({ isActive }) =>
                `rounded-md px-3 py-2 text-sm whitespace-nowrap ${isActive ? 'bg-raised font-medium' : 'text-muted hover:text-ink'}`}
            >
              {name}
            </NavLink>
          ))}
        </nav>
        <div role="status" className="px-5 pb-4 text-xs text-muted md:mt-auto md:pb-6">
          {error ? <span className="text-critical">✕ Backend not reachable</span>
            : !health ? 'Connecting…'
              : (
                <>
                  <span><span aria-hidden className="text-good">●</span> Backend connected</span>
                  <span className="mt-1 hidden md:block">
                    {health.ocr_engine.loaded ? 'OCR model ready (CPU)' : 'OCR model loads on first use'}
                  </span>
                </>
              )}
        </div>
      </aside>
      <main className="min-w-0">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/signs" element={<Signs />} />
          <Route path="/single" element={<SingleImage />} />
          <Route path="/batch" element={<Batch />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/review" element={<Review />} />
          <Route path="*" element={<Page title="Page not found" description=""><Empty>Choose a page from the menu.</Empty></Page>} />
        </Routes>
      </main>
    </div>
  )
}

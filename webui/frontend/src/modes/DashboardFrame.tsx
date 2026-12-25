// The output dashboard (webui/frontend/public/dashboard), hosted as an iframe on one run folder: empty
// slots for the kinds of plot in the folder, filled by dropdown or drag, tiles moved and resized,
// animations played, interactive HTML opened in its own tab. Its own run bar can move to another
// folder; it reports which one it shows with a 'dashboard:run' message.
// URL contract (unchanged): /dashboard/dashboard.html?api=/api/results&run=<folder>
import { useEffect } from 'react'

export const dashboardUrl = (folder: string) =>
  `/dashboard/dashboard.html?api=${encodeURIComponent('/api/results')}&run=${encodeURIComponent(folder)}`

export default function DashboardFrame({ folder, reload = 0, onShown }: { folder: string; reload?: number; onShown?: (run: string, plots: number) => void }) {
  useEffect(() => {
    if (!onShown) return
    const on = (e: MessageEvent) => { if (e.data?.type === 'dashboard:run' && typeof e.data.run === 'string') onShown(e.data.run, e.data.plots) }
    window.addEventListener('message', on)
    return () => window.removeEventListener('message', on)
  }, [onShown])
  const src = dashboardUrl(folder)
  return <iframe id="run-dashboard" key={`${src}#${reload}`} src={src} title="Output dashboard" className="absolute inset-0 w-full h-full border-0 bg-paper" />
}

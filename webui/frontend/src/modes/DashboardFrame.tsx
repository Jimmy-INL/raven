// The output dashboard (webui/frontend/public/dashboard), hosted as an iframe on one run folder: empty
// slots for the kinds of plot in the folder, filled by dropdown or drag, tiles moved and resized,
// animations played, interactive HTML opened in its own tab. Hosted with embedded=1: the page hides
// its own run bar (Results' run bar is the one run control) and follows Studio's theme (theme= when
// it loads, then 'studio:theme' messages). It reports the folder it shows, with its plot and kind
// counts, in a 'dashboard:run' message.
// URL contract: /dashboard/dashboard.html?api=/api/results&run=<folder>[&embedded=1&theme=<light|dark>]
// (without embedded=1 the page is the standalone dashboard, with its own run bar and theme toggle)
import { useEffect, useMemo, useRef } from 'react'
import { useDeck } from '../lib/store'

export const dashboardUrl = (folder: string, embed?: { theme: string }) =>
  `/dashboard/dashboard.html?api=${encodeURIComponent('/api/results')}&run=${encodeURIComponent(folder)}${embed ? `&embedded=1&theme=${embed.theme}` : ''}`

/** what the dashboard shows: its folder, and how many plots and kinds of plot it found there */
export interface DashboardShown { run: string; plots: number | null; kinds: number | null }

export default function DashboardFrame({ folder, reload = 0, onShown }: { folder: string; reload?: number; onShown?: (shown: DashboardShown) => void }) {
  const theme = useDeck(s => s.theme)
  const frame = useRef<HTMLIFrameElement>(null)
  useEffect(() => {
    if (!onShown) return
    const count = (v: unknown) => typeof v === 'number' ? v : null
    const on = (e: MessageEvent) => {
      if (e.data?.type === 'dashboard:run' && typeof e.data.run === 'string') onShown({ run: e.data.run, plots: count(e.data.plots), kinds: count(e.data.kinds) })
    }
    window.addEventListener('message', on)
    return () => window.removeEventListener('message', on)
  }, [onShown])
  // the theme goes into the URL only when the frame (re)loads; a later switch is sent as a message
  const src = useMemo(() => dashboardUrl(folder, { theme: useDeck.getState().theme }), [folder, reload])   // eslint-disable-line react-hooks/exhaustive-deps
  const tell = () => { frame.current?.contentWindow?.postMessage({ type: 'studio:theme', theme: useDeck.getState().theme }, window.location.origin) }
  useEffect(tell, [theme])
  return <iframe ref={frame} id="run-dashboard" key={`${folder}#${reload}`} src={src} onLoad={tell} title="Output dashboard" className="absolute inset-0 w-full h-full border-0 bg-paper" />
}

// What a run produced, under Run > Outputs.
//   Plots       the output dashboard (webui/frontend/public/dashboard): empty slots for the kinds of
//               plot in the run folder, filled by dropdown or drag, tiles moved and resized, animations
//               played, interactive HTML opened in its own tab. Opens on this run's working directory;
//               its run bar switches to any earlier run (recent runs, or Browse... to a folder).
//   Data files  every file the run wrote (CSV, text, PDF ...), see Outputs.tsx.
import { useEffect, useState } from 'react'
import { BarChart3, FileText } from 'lucide-react'
import { api, type RunSummary } from '../lib/api'
import Outputs from './Outputs'

export default function RunResults({ run }: { run: RunSummary }) {
  const [folder, setFolder] = useState<string | null>(null)
  const [tab, setTab] = useState<'plots' | 'data'>('plots')
  const [shown, setShown] = useState<{ run: string; plots: number } | null>(null)
  const [reload, setReload] = useState(0)
  useEffect(() => {
    let live = true
    setFolder(null)
    api.outputs(run.id).then(o => { if (live) setFolder(o.folder) }).catch(() => { if (live) setFolder('') })
    return () => { live = false }
  }, [run.id])
  // the dashboard reports which run it shows (the user may have browsed to an older one)
  useEffect(() => {
    const on = (e: MessageEvent) => { if (e.data?.type === 'dashboard:run') setShown({ run: e.data.run, plots: e.data.plots }) }
    window.addEventListener('message', on)
    return () => window.removeEventListener('message', on)
  }, [])
  const src = folder ? `/dashboard/dashboard.html?api=${encodeURIComponent('/api/results')}&run=${encodeURIComponent(folder)}` : null
  const elsewhere = shown && folder && shown.run !== folder
  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center gap-2 h-10 px-4 border-b border-line bg-panel-2">
        <div className="flex items-center rounded-s border border-line p-0.5 bg-panel" role="tablist" aria-label="Outputs view">
          <button role="tab" aria-selected={tab === 'plots'} onClick={() => setTab('plots')}
            className={`inline-flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] text-xs cursor-pointer ${tab === 'plots' ? 'bg-cher text-on-cher' : 'text-ink-2 hover:bg-sunk'}`}>
            <BarChart3 size={13} aria-hidden />Plots dashboard</button>
          <button role="tab" aria-selected={tab === 'data'} onClick={() => setTab('data')}
            className={`inline-flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] text-xs cursor-pointer ${tab === 'data' ? 'bg-cher text-on-cher' : 'text-ink-2 hover:bg-sunk'}`}>
            <FileText size={13} aria-hidden />Data files</button>
        </div>
        {tab === 'plots' && elsewhere && (
          <span className="text-xs text-warn">Showing an earlier run, not {run.name}.
            <button className="ml-1.5 underline cursor-pointer" onClick={() => { setShown(null); setReload(n => n + 1) }}>Back to this run</button>
          </span>
        )}
      </div>
      <div className="flex-1 min-h-0 relative">
        {tab === 'data' ? <Outputs run={run} />
          : folder === null ? <div className="absolute inset-0 grid place-items-center text-sm text-ink-2">Finding this run's folder…</div>
          : !src ? <div className="absolute inset-0 grid place-items-center text-sm text-ink-2">RAVEN did not report a working directory for this run.</div>
          : <iframe id="run-dashboard" key={`${src}#${reload}`} src={src} title="Output dashboard" className="absolute inset-0 w-full h-full border-0 bg-paper" />}
      </div>
    </div>
  )
}

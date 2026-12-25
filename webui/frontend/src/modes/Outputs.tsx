// Data files of a run folder (Results > Data files): everything RAVEN wrote there, with a picker to
// choose which files to look at side by side, and a quick plot of any printed CSV.
//   left   every output, plots first; tick the ones to show, filter by name
//   right  the ticked outputs as tiles (1, 2 or 3 columns); click a tile to enlarge it
// The source is a Studio run (only the files it wrote) or any folder. The selection is remembered per
// folder, so re-running the same deck shows the same files.
import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { ChartLine, ChevronRight, ExternalLink, FileText, Image as ImageIcon, LayoutGrid, Maximize2, Minimize2, RefreshCw, Search, Table, X } from 'lucide-react'
import { stamped, type OutputFile, type OutputSource, type RunOutputs } from '../lib/api'

// the quick-plot panel and its chart library load on first use
const CsvPlot = lazy(() => import('./CsvPlot'))

const KIND_ORDER: OutputFile['kind'][] = ['image', 'html', 'pdf', 'table', 'text']
const KIND_LABEL: Record<OutputFile['kind'], string> = { image: 'Plots', html: 'Interactive plots', pdf: 'PDFs', table: 'Printed data (CSV)', text: 'Text' }
const KIND_ICON = { image: ImageIcon, html: LayoutGrid, pdf: FileText, table: Table, text: FileText }

const storeKey = (folder: string) => `raven-studio:outputs:${folder}`
function loadPicked(folder: string): string[] | null {
  try { const v = localStorage.getItem(storeKey(folder)); return v ? JSON.parse(v) : null } catch { return null }
}
function savePicked(folder: string, picked: string[]) {
  try { localStorage.setItem(storeKey(folder), JSON.stringify(picked)) } catch { /* private mode: selection is per session */ }
}

export default function Outputs({ source }: { source: OutputSource }) {
  const [out, setOut] = useState<RunOutputs | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState<string[]>([])
  const [cols, setCols] = useState(2)
  const [zoomed, setZoomed] = useState<string | null>(null)
  const [plotting, setPlotting] = useState<{ title: string; files: OutputFile[]; initial: string } | null>(null)

  const refresh = () => source.list().then(o => { setOut(o); setError(null) }).catch(e => setError(String(e)))
  // poll while the run is going so plots appear as RAVEN writes them
  useEffect(() => {
    refresh()
    if (!source.live) return
    const t = setInterval(refresh, 2500)
    return () => clearInterval(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source])

  const files = out?.files ?? []
  const memo = out?.folder ?? source.key
  // first time a deck's outputs appear: show its plots (up to 4); later, whatever was picked last time
  useEffect(() => {
    if (!files.length) return
    setPicked(prev => {
      const known = new Set(files.map(f => f.path))
      const remembered = loadPicked(memo)?.filter(p => known.has(p))
      if (prev.length) return prev.filter(p => known.has(p))
      if (remembered?.length) return remembered
      return files.filter(f => f.kind === 'image' || f.kind === 'html').slice(0, 4).map(f => f.path)
    })
  }, [files, memo])
  useEffect(() => { if (files.length) savePicked(memo, picked) }, [picked, memo, files.length])

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase()
    return KIND_ORDER.map(kind => {
      const mine = files.filter(f => f.kind === kind && (!q || f.path.toLowerCase().includes(q)))
        .sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }))
      return { kind, files: mine, rows: seriesRows(mine) }
    }).filter(g => g.files.length)
  }, [files, query])
  const [openSeries, setOpenSeries] = useState<Record<string, boolean>>({})
  const byPath = useMemo(() => new Map(files.map(f => [f.path, f])), [files])
  const toggle = (p: string) => setPicked(ps => ps.includes(p) ? ps.filter(x => x !== p) : [...ps, p])
  const tiles = picked.map(p => byPath.get(p)).filter((f): f is OutputFile => !!f)
  // Plot on a CSV opens its whole numbered series (if any), so the panel can step through or overlay it
  const seriesOf = useMemo(() => {
    const m = new Map<string, Row>()
    for (const r of seriesRows(files.filter(f => f.kind === 'table').sort((a, b) => a.path.localeCompare(b.path, undefined, { numeric: true }))))
      for (const f of r.files) m.set(f.path, r)
    return m
  }, [files])
  const plotFile = (f: OutputFile) => {
    const r = seriesOf.get(f.path)
    setPlotting(r?.series ? { title: r.key, files: r.files, initial: f.path } : { title: f.path, files: [f], initial: f.path })
  }
  const plotSeries = (r: Row) => setPlotting({ title: r.key, files: r.files, initial: r.files[0].path })

  return (
    <div className="grid grid-cols-[260px_1fr] h-full min-h-0">
      <aside className="border-r border-line bg-panel flex flex-col min-h-0" aria-label="Run outputs">
        <div className="px-3 pt-3 pb-2 border-b border-line">
          <div className="flex items-center justify-between mb-2">
            <h2 className="panel-title">Outputs</h2>
            <button className="btn-quiet h-7 px-1.5" onClick={refresh} aria-label="Refresh outputs" title="Refresh"><RefreshCw size={13} aria-hidden /></button>
          </div>
          <label className="relative block">
            <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-3" aria-hidden />
            <input className="field pl-8 h-8" placeholder="Filter outputs" value={query} onChange={e => setQuery(e.target.value)} aria-label="Filter outputs" />
          </label>
          {out?.folder && <p className="mt-2 text-2xs text-ink-3 font-code truncate" title={out.folder}>{out.folder}</p>}
          {out?.total && out.total > files.length ? <p className="mt-1 text-2xs text-warn">Showing {files.length} of {out.total} files (plots first).</p> : null}
          {out?.truncated ? <p className="mt-1 text-2xs text-warn">A large folder: only part of it was searched.</p> : null}
        </div>
        <div className="flex-1 min-h-0 overflow-auto px-1.5 py-2">
          {error && <p className="px-2 text-xs text-bad">{error}</p>}
          {!error && !files.length && (
            <p className="px-2 text-xs text-ink-2">{source.live ? 'Waiting for RAVEN to write outputs…' : 'No plots or data files in this folder.'}</p>
          )}
          {groups.map(g => {
            const Icon = KIND_ICON[g.kind]
            const all = g.files.every(f => picked.includes(f.path))
            return (
              <section key={g.kind} className="mb-2">
                <div className="flex items-center gap-1.5 px-2 h-7">
                  <Icon size={13} className="text-ink-3" aria-hidden />
                  <span className="text-xs font-medium text-ink">{KIND_LABEL[g.kind]}</span>
                  <span className="text-2xs text-ink-3 tabular-nums">{g.files.length}</span>
                  <button className="ml-auto text-2xs text-cher hover:underline cursor-pointer"
                    onClick={() => setPicked(ps => all ? ps.filter(p => !g.files.some(f => f.path === p)) : [...ps, ...g.files.map(f => f.path).filter(p => !ps.includes(p))])}>
                    {all ? 'none' : 'all'}
                  </button>
                </div>
                <ul>
                  {g.rows.map(row => row.series ? (
                    <li key={row.key}>
                      <div className="flex items-center">
                      <button className="flex-1 min-w-0 flex items-center gap-1.5 px-2 h-7 rounded-s hover:bg-sunk cursor-pointer text-left" aria-expanded={!!openSeries[row.key]}
                        onClick={() => setOpenSeries(o => ({ ...o, [row.key]: !o[row.key] }))} title={`${row.files.length} files numbered like ${row.files[0].path}`}>
                        <ChevronRight size={12} className="text-ink-3 transition-transform" style={{ transform: openSeries[row.key] ? 'rotate(90deg)' : undefined }} aria-hidden />
                        <span className="font-code text-[12px] text-ink truncate">{row.key}</span>
                        <span className="ml-auto text-2xs text-ink-3 tabular-nums">{row.files.length} files</span>
                      </button>
                      {g.kind === 'table' && <PlotButton label={`Plot ${row.key}`} onClick={() => plotSeries(row)} />}
                      </div>
                      {openSeries[row.key] && (
                        <ul className="pl-4">{row.files.map(f => <FileRow key={f.path} f={f} on={picked.includes(f.path)} toggle={toggle} onPlot={g.kind === 'table' ? plotFile : undefined} />)}</ul>
                      )}
                    </li>
                  ) : <FileRow key={row.key} f={row.files[0]} on={picked.includes(row.files[0].path)} toggle={toggle} onPlot={g.kind === 'table' ? plotFile : undefined} />)}
                </ul>
              </section>
            )
          })}
        </div>
      </aside>
      <section className="flex flex-col min-h-0">
        <div className="flex items-center gap-2 h-11 px-4 border-b border-line bg-panel">
          <span className="text-sm text-ink-2">{tiles.length ? `${tiles.length} shown` : 'Tick outputs on the left to show them here'}</span>
          <div className="ml-auto flex items-center gap-1" role="group" aria-label="Columns">
            {[1, 2, 3].map(n => (
              <button key={n} className={`h-7 w-7 rounded-s text-xs tabular-nums cursor-pointer ${cols === n ? 'bg-cher text-on-cher' : 'hover:bg-sunk text-ink-2'}`}
                onClick={() => setCols(n)} aria-pressed={cols === n} aria-label={`${n} column${n > 1 ? 's' : ''}`}>{n}</button>
            ))}
          </div>
        </div>
        <div className="flex-1 min-h-0 overflow-auto p-4">
          <div className="grid gap-4" style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}>
            {tiles.map(f => <Tile key={f.path} source={source} file={f} onZoom={() => setZoomed(f.path)} onClose={() => toggle(f.path)} onPlot={f.kind === 'table' ? () => plotFile(f) : undefined} />)}
          </div>
        </div>
      </section>
      {zoomed && byPath.get(zoomed) && (
        <div className="fixed inset-0 z-50 bg-[color-mix(in_srgb,var(--paper)_70%,transparent)] backdrop-blur-sm p-8 flex" onClick={() => setZoomed(null)} role="dialog" aria-label={zoomed}>
          <div className="flex-1 min-h-0 flex flex-col rounded-m border border-line bg-panel shadow-2" onClick={e => e.stopPropagation()}>
            <TileHead source={source} file={byPath.get(zoomed)!} zoomed onZoom={() => setZoomed(null)} onClose={() => setZoomed(null)}
              onPlot={byPath.get(zoomed)!.kind === 'table' ? () => { const f = byPath.get(zoomed)!; setZoomed(null); plotFile(f) } : undefined} />
            <div className="flex-1 min-h-0"><Body source={source} file={byPath.get(zoomed)!} tall /></div>
          </div>
        </div>
      )}
      {plotting && (
        <Suspense fallback={<div className="fixed inset-0 z-50 grid place-items-center text-sm text-ink-2">Loading the plot...</div>}>
          <CsvPlot key={`${plotting.title}#${plotting.initial}`} source={source} title={plotting.title} files={plotting.files} initial={plotting.initial} onClose={() => setPlotting(null)} />
        </Suspense>
      )}
    </div>
  )
}

// Numbered files that belong together (a HistorySet prints histories_0.csv ... histories_499.csv) are
// shown as one folded row, so the files people want (plots, the summary CSV) stay easy to find.
type Row = { key: string; series: boolean; files: OutputFile[] }
function seriesRows(files: OutputFile[]): Row[] {
  const stemOf = (p: string) => p.replace(/_\d+(\.[^./]+)$/, '_*$1')
  const by = new Map<string, OutputFile[]>()
  for (const f of files) {
    const s = stemOf(f.path)
    by.set(s, [...(by.get(s) ?? []), f])
  }
  const rows: Row[] = []
  const done = new Set<string>()
  for (const f of files) {
    const s = stemOf(f.path)
    const group = by.get(s)!
    if (s !== f.path && group.length >= 3) {
      if (!done.has(s)) { rows.push({ key: s, series: true, files: group }); done.add(s) }
    } else rows.push({ key: f.path, series: false, files: [f] })
  }
  return rows
}

function FileRow({ f, on, toggle, onPlot }: { f: OutputFile; on: boolean; toggle: (p: string) => void; onPlot?: (f: OutputFile) => void }) {
  return (
    <li className="flex items-center">
      <label className={`flex-1 min-w-0 flex items-center gap-2 px-2 h-7 rounded-s cursor-pointer ${on ? 'bg-cher-soft' : 'hover:bg-sunk'}`} title={f.path}>
        <input type="checkbox" className="accent-[var(--cherenkov)]" checked={on} onChange={() => toggle(f.path)} />
        <span className="font-code text-[12px] text-ink truncate">{f.path}</span>
      </label>
      {onPlot && <PlotButton label={`Plot ${f.path}`} onClick={() => onPlot(f)} />}
    </li>
  )
}

function PlotButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button className="btn-quiet h-7 px-1.5 shrink-0" onClick={onClick} aria-label={label} title="Plot columns of this CSV">
      <ChartLine size={13} aria-hidden />
    </button>
  )
}

function TileHead({ source, file, zoomed, onZoom, onClose, onPlot }: { source: OutputSource; file: OutputFile; zoomed?: boolean; onZoom: () => void; onClose: () => void; onPlot?: () => void }) {
  const Icon = KIND_ICON[file.kind]
  return (
    <div className="flex items-center gap-2 h-9 px-3 border-b border-line">
      <Icon size={13} className="text-ink-3" aria-hidden />
      <span className="font-code text-[12px] text-ink truncate" title={file.path}>{file.path}</span>
      <span className="ml-auto flex items-center gap-0.5">
        {onPlot && <PlotButton label={`Plot ${file.path}`} onClick={onPlot} />}
        <button className="btn-quiet h-7 px-1.5" onClick={onZoom} aria-label={zoomed ? 'Back to the grid' : 'Enlarge'}>{zoomed ? <Minimize2 size={13} aria-hidden /> : <Maximize2 size={13} aria-hidden />}</button>
        <a className="btn-quiet h-7 px-1.5" href={source.fileUrl(file.path)} target="_blank" rel="noreferrer" aria-label="Open in a new tab"><ExternalLink size={13} aria-hidden /></a>
        <button className="btn-quiet h-7 px-1.5" onClick={onClose} aria-label={zoomed ? 'Close' : 'Remove from the dashboard'}><X size={13} aria-hidden /></button>
      </span>
    </div>
  )
}

function Tile({ source, file, onZoom, onClose, onPlot }: { source: OutputSource; file: OutputFile; onZoom: () => void; onClose: () => void; onPlot?: () => void }) {
  return (
    <figure className="rounded-m border border-line bg-panel shadow-1 overflow-hidden flex flex-col">
      <TileHead source={source} file={file} onZoom={onZoom} onClose={onClose} onPlot={onPlot} />
      <div className="h-[340px]"><Body source={source} file={file} /></div>
    </figure>
  )
}

function Body({ source, file, tall }: { source: OutputSource; file: OutputFile; tall?: boolean }) {
  // cache-bust with the modification time so a re-run shows the new plot, not the browser's copy
  const url = stamped(source.fileUrl(file.path), file.modified)
  if (file.kind === 'image') return <img src={url} alt={file.name} className="w-full h-full object-contain bg-white" loading="lazy" />
  if (file.kind === 'html' || file.kind === 'pdf') return <iframe src={url} title={file.name} className="w-full h-full border-0 bg-white" />
  return <TextPreview url={url} table={file.kind === 'table'} tall={tall} />
}

function TextPreview({ url, table, tall }: { url: string; table: boolean; tall?: boolean }) {
  const [text, setText] = useState<string | null>(null)
  useEffect(() => { fetch(url).then(r => r.text()).then(t => setText(t.slice(0, 200_000))).catch(() => setText('could not load')) }, [url])
  if (text === null) return <div className="p-3 text-xs text-ink-3">Loading…</div>
  if (!table) return <pre className="h-full overflow-auto p-3 text-[11.5px] leading-[17px] font-code text-ink-2 whitespace-pre-wrap">{text}</pre>
  const rows = text.trim().split(/\r?\n/).slice(0, tall ? 2000 : 200).map(l => l.split(','))
  const [head, ...body] = rows
  return (
    <div className="h-full overflow-auto">
      <table className="text-[11.5px] font-code tabular-nums border-collapse">
        <thead className="sticky top-0 bg-panel-2">
          <tr>{head?.map((h, i) => <th key={i} className="px-2 py-1 text-left font-medium text-ink border-b border-line whitespace-nowrap">{h}</th>)}</tr>
        </thead>
        <tbody>
          {body.map((r, i) => <tr key={i} className="odd:bg-sunk/40">{r.map((c, j) => <td key={j} className="px-2 py-0.5 text-ink-2 whitespace-nowrap">{c}</td>)}</tr>)}
        </tbody>
      </table>
    </div>
  )
}

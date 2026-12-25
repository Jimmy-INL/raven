// Quick plot of printed CSVs (Results > Data files > Plot): pick x and one or more y columns, lines or
// points, log axes, a hover readout, and export of what is shown (PNG or CSV). A numbered series
// (histories_0..N.csv) shows one file at a time or overlays a few. Loaded lazily together with
// uPlot, so the main bundle does not carry the chart library. Separate from the Plots dashboard.
import { useEffect, useMemo, useRef, useState } from 'react'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import './csvplot.css'
import { ChartLine, ChartScatter, ChevronLeft, ChevronRight, FileDown, ImageDown, X } from 'lucide-react'
import { stamped, type OutputFile, type OutputSource } from '../lib/api'
import { alignSeries, alignedToCsv, parseCsv, typeColumns, type Column, type PlotSource } from '../lib/csv'

const BIG = 5 * 1024 * 1024      // larger files are thinned by the server before they are sent
const SAMPLE_ROWS = 20000
const MAX_SERIES = 8
const MAX_FILES = 8
// categorical slots in fixed order, with light and dark steps of the same hues
const PALETTE = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'],
  dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'],
}

interface Loaded { columns: Column[]; rows: number; total: number; step: number }
const cache = new Map<string, Promise<Loaded>>()
function load(source: OutputSource, f: OutputFile): Promise<Loaded> {
  const key = `${source.key}\u0000${f.path}\u0000${f.modified}`
  let p = cache.get(key)
  if (!p) {
    const table = f.size > BIG
      ? source.csvSample(f.path, SAMPLE_ROWS).then(s => ({ t: { columns: s.columns, rows: s.rows }, total: s.total, step: s.step }))
      : fetch(stamped(source.fileUrl(f.path), f.modified)).then(async r => {
        if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
        const t = parseCsv(await r.text())
        return { t, total: t.rows.length, step: 1 }
      })
    p = table.then(({ t, total, step }) => ({ columns: typeColumns(t), rows: t.rows.length, total, step }))
    p.catch(() => cache.delete(key))
    if (cache.size >= 32) cache.delete(cache.keys().next().value!)
    cache.set(key, p)
  }
  return p
}

function useTheme(): 'light' | 'dark' {
  const read = () => document.documentElement.dataset.theme === 'dark' ? 'dark' as const : 'light' as const
  const [t, setT] = useState(read)
  useEffect(() => {
    const mo = new MutationObserver(() => setT(read()))
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => mo.disconnect()
  }, [])
  return t
}

const fmt = (v: number | null | undefined) => v === null || v === undefined || Number.isNaN(v) ? '-'
  : Number.isInteger(v) && Math.abs(v) < 1e15 ? String(v)
  : Math.abs(v) >= 1e6 || Math.abs(v) < 1e-3 ? v.toExponential(4) : String(+v.toPrecision(6))

// axis ticks: short, exponent only for very large or very small magnitudes
const tick = (v: number | null) => {
  if (v === null || !Number.isFinite(v)) return ''
  const a = Math.abs(v)
  if (a !== 0 && (a >= 1e6 || a < 1e-4)) return v.toExponential(2).replace(/\.?0+e/, 'e').replace('e+', 'e')
  return String(+v.toPrecision(6))
}

function download(blob: Blob, name: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}

const monotonic = (v: Float64Array) => { for (let i = 1; i < v.length; i++) if (v[i] < v[i - 1]) return false; return true }

export default function CsvPlot({ source, files, title, initial, onClose }: { source: OutputSource; files: OutputFile[]; title: string; initial?: string; onClose: () => void }) {
  const theme = useTheme()
  const [chosen, setChosen] = useState<string[]>(() => [initial && files.some(f => f.path === initial) ? initial : files[0].path])
  const [loaded, setLoaded] = useState<Record<string, Loaded>>({})
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [x, setX] = useState('')
  const [ys, setYs] = useState<string[]>([])
  const [points, setPoints] = useState<boolean | null>(null)     // null: pick from the data
  const [logX, setLogX] = useState(false)
  const [logY, setLogY] = useState(false)
  const [fileQuery, setFileQuery] = useState('')
  const [hidden, setHidden] = useState<Set<number>>(new Set())
  const wrap = useRef<HTMLDivElement>(null)
  const legend = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const closeBtn = useRef<HTMLButtonElement>(null)
  const byPath = useMemo(() => new Map(files.map(f => [f.path, f])), [files])

  useEffect(() => { closeBtn.current?.focus() }, [])
  useEffect(() => {
    const on = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [onClose])

  useEffect(() => {
    let live = true
    for (const p of chosen) {
      const f = byPath.get(p)
      if (!f || loaded[p] || errors[p]) continue
      load(source, f).then(l => { if (live) setLoaded(s => ({ ...s, [p]: l })) })
        .catch(e => { if (live) setErrors(s => ({ ...s, [p]: String(e) })) })
    }
    return () => { live = false }
  }, [chosen, byPath, source, loaded, errors])

  const sources: PlotSource[] = useMemo(() => chosen.filter(p => loaded[p]).map(p => ({ label: p, columns: loaded[p].columns })), [chosen, loaded])
  const numeric = useMemo(() => {
    const names: string[] = []
    for (const s of sources) for (const c of s.columns) if (c.kind === 'numeric' && !names.includes(c.name)) names.push(c.name)
    return names
  }, [sources])
  const unplottable = useMemo(() => sources[0]?.columns.filter(c => c.kind !== 'numeric') ?? [], [sources])

  // first columns seen: x is a time-like column if there is one, y the next numeric column
  useEffect(() => {
    if (!numeric.length) return
    if (!numeric.includes(x)) {
      const nx = numeric.find(n => /^time$/i.test(n)) ?? numeric[0]
      setX(nx)
      // a column that changes says more than a constant one (histories repeat their inputs per row)
      const varies = (n: string) => { const c = sources[0]?.columns.find(k => k.name === n); return !!c && c.values.some(v => Number.isFinite(v) && v !== c.values.find(Number.isFinite)) }
      setYs(prev => {
        const keep = prev.filter(y => numeric.includes(y) && y !== nx)
        if (keep.length) return keep
        const rest = numeric.filter(n => n !== nx)
        return [rest.find(varies) ?? rest[0]].filter(Boolean) as string[]
      })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [numeric, x])

  const perFile = Math.max(1, Math.floor(MAX_SERIES / Math.max(1, chosen.length)))
  const shownYs = useMemo(() => ys.filter(y => y !== x && numeric.includes(y)).slice(0, perFile), [ys, x, numeric, perFile])
  const xCol = sources[0]?.columns.find(c => c.name === x)
  const asPoints = points ?? (xCol ? !monotonic(xCol.values) : false)
  const aligned = useMemo(() => alignSeries(sources, x, shownYs, { logX, logY }), [sources, x, shownYs, logX, logY])

  useEffect(() => {
    const el = wrap.current
    if (!el || !aligned.series.length || !aligned.x.length) return
    const css = getComputedStyle(document.documentElement)
    const v = (n: string) => css.getPropertyValue(n).trim()
    const colors = PALETTE[theme]
    const ui = v('--font-ui') || 'system-ui, sans-serif'
    const axis = (label: string): uPlot.Axis => ({
      stroke: v('--ink-2'), grid: { stroke: v('--line'), width: 1 }, ticks: { stroke: v('--line'), width: 1, size: 4 },
      font: `12px ${ui}`, labelFont: `500 12.5px ${ui}`, label, values: (_u, ticks) => ticks.map(tick),
    })
    const yLabel = shownYs.length === 1 ? shownYs[0] : ''
    const opts: uPlot.Options = {
      width: el.clientWidth, height: el.clientHeight,
      scales: { x: { time: false, distr: logX ? 3 : 1 }, y: { distr: logY ? 3 : 1 } },
      axes: [axis(x), { ...axis(yLabel), size: 72 }],
      series: [
        { label: x, value: (_u, val) => fmt(val) },
        ...aligned.series.map((s, i): uPlot.Series => ({
          label: s.label, stroke: colors[i], width: 2, spanGaps: true, value: (_u, val) => fmt(val),
          ...(asPoints ? { paths: () => null, points: { show: true, size: 8, width: 1, fill: colors[i], stroke: v('--panel') } } : {}),
        })),
      ],
      cursor: { hover: { skip: [null, undefined] }, points: { size: 9 } },
      legend: { live: true, mount: (_u, table) => legend.current?.appendChild(table) },
      hooks: { setSeries: [(u: uPlot) => setHidden(new Set(u.series.map((s, i) => s.show ? -1 : i - 1).filter(i => i >= 0)))] },
    }
    const u = new uPlot(opts, [aligned.x, ...aligned.series.map(s => s.values)] as uPlot.AlignedData, el)
    plot.current = u
    setHidden(new Set())
    const ro = new ResizeObserver(() => u.setSize({ width: el.clientWidth, height: el.clientHeight }))
    ro.observe(el)
    return () => { ro.disconnect(); u.destroy(); legend.current?.replaceChildren(); plot.current = null }
  }, [aligned, asPoints, logX, logY, theme, x, shownYs])

  const stem = title.replace(/\.csv$/i, '').replace(/[^\w.-]+/g, '_')
  const shownSeries = aligned.series.filter((_s, i) => !hidden.has(i))
  const exportCsv = () => download(new Blob([alignedToCsv({ ...aligned, series: shownSeries }, x, sources)], { type: 'text/csv' }), `${stem}-plot.csv`)
  const exportPng = () => {
    const u = plot.current
    if (!u) return
    const src = u.ctx.canvas
    const r = src.width / Math.max(1, u.width)
    const css = getComputedStyle(document.documentElement)
    const ui = css.getPropertyValue('--font-ui').trim() || 'system-ui, sans-serif'
    const colors = PALETTE[theme]
    const items = aligned.series.map((s, i) => ({ label: s.label, color: colors[i], i })).filter(it => !hidden.has(it.i))
    const probe = document.createElement('canvas').getContext('2d')!
    probe.font = `${12 * r}px ${ui}`
    const pad = 12 * r, lh = 20 * r, sw = 10 * r, gap = 18 * r
    const lines: { label: string; color: string; x: number }[][] = [[]]
    let cx = pad
    for (const it of items.length > 1 ? items : []) {
      const w = sw + 6 * r + probe.measureText(it.label).width
      if (cx + w > src.width - pad && lines[lines.length - 1].length) { lines.push([]); cx = pad }
      lines[lines.length - 1].push({ label: it.label, color: it.color, x: cx })
      cx += w + gap
    }
    const legendH = items.length > 1 ? pad + lines.length * lh : 0
    const out = document.createElement('canvas')
    out.width = src.width
    out.height = src.height + legendH
    const ctx = out.getContext('2d')!
    ctx.fillStyle = css.getPropertyValue('--panel').trim() || '#fff'
    ctx.fillRect(0, 0, out.width, out.height)
    ctx.drawImage(src, 0, 0)
    ctx.font = `${12 * r}px ${ui}`
    ctx.textBaseline = 'middle'
    lines.forEach((line, li) => line.forEach(it => {
      const y = src.height + pad + li * lh + lh / 2 - 4 * r
      ctx.fillStyle = it.color
      ctx.fillRect(it.x, y - sw / 2, sw, sw)
      ctx.fillStyle = css.getPropertyValue('--ink').trim() || '#000'
      ctx.fillText(it.label, it.x + sw + 6 * r, y)
    }))
    out.toBlob(b => { if (b) download(b, `${stem}.png`) }, 'image/png')
  }

  const series = files.length > 1
  const visibleFiles = useMemo(() => {
    const q = fileQuery.trim().toLowerCase()
    return q ? files.filter(f => f.path.toLowerCase().includes(q)) : files
  }, [files, fileQuery])
  const step = (d: number) => {
    const i = files.findIndex(f => f.path === chosen[0])
    const next = files[Math.min(files.length - 1, Math.max(0, i + d))]
    if (next) setChosen([next.path])
  }
  const toggleFile = (p: string) => setChosen(cs => cs.includes(p) ? (cs.length > 1 ? cs.filter(c => c !== p) : cs) : cs.length >= MAX_FILES ? cs : [...cs, p])
  const toggleY = (n: string) => setYs(prev => prev.includes(n) ? prev.filter(y => y !== n) : [...prev.filter(y => y !== x && numeric.includes(y)), n])
  const thinned = chosen.map(p => ({ p, l: loaded[p] })).filter(o => o.l && o.l.step > 1)
  const pending = chosen.some(p => !loaded[p] && !errors[p])
  const errs = chosen.filter(p => errors[p])

  return (
    <div className="fixed inset-0 z-50 bg-[color-mix(in_srgb,var(--paper)_70%,transparent)] backdrop-blur-sm p-6 flex" onClick={onClose} role="dialog" aria-modal="true" aria-label={`Plot ${title}`}>
      <div className="csvplot flex-1 min-h-0 min-w-0 flex flex-col rounded-m border border-line bg-panel shadow-2" onClick={e => e.stopPropagation()}>
        <div className="flex items-center gap-2 h-11 px-3 border-b border-line">
          <ChartLine size={14} className="text-ink-3" aria-hidden />
          <h2 className="panel-title truncate">Plot <span className="font-code font-normal text-[13px]">{title}</span></h2>
          {series && <span className="text-2xs text-ink-3 tabular-nums">{chosen.length} of {files.length} files</span>}
          <span className="ml-auto flex items-center gap-1">
            <button className="btn-line h-7 px-2 text-xs" onClick={exportPng} disabled={!aligned.x.length} title="Save the plot as a PNG image"><ImageDown size={13} aria-hidden />PNG</button>
            <button className="btn-line h-7 px-2 text-xs" onClick={exportCsv} disabled={!aligned.x.length} title="Save the plotted columns as CSV"><FileDown size={13} aria-hidden />CSV</button>
            <button ref={closeBtn} className="btn-quiet h-7 px-1.5" onClick={onClose} aria-label="Close the plot"><X size={14} aria-hidden /></button>
          </span>
        </div>
        <div className="flex-1 min-h-0 grid grid-cols-[250px_1fr]">
          <aside className="border-r border-line bg-panel-2 overflow-auto p-3 flex flex-col gap-4 text-sm" aria-label="Plot settings">
            {series && (
              <section>
                <div className="flex items-center gap-1 mb-1.5">
                  <h3 className="text-xs font-medium text-ink">Files</h3>
                  <span className="ml-auto flex items-center">
                    <button className="btn-quiet h-6 px-1" onClick={() => step(-1)} aria-label="Previous file" disabled={files[0].path === chosen[0]}><ChevronLeft size={13} aria-hidden /></button>
                    <button className="btn-quiet h-6 px-1" onClick={() => step(1)} aria-label="Next file" disabled={files[files.length - 1].path === chosen[0]}><ChevronRight size={13} aria-hidden /></button>
                  </span>
                </div>
                {files.length > 10 && <input className="field h-7 text-xs mb-1.5" placeholder="Filter files" value={fileQuery} onChange={e => setFileQuery(e.target.value)} aria-label="Filter files" />}
                <ul className="max-h-48 overflow-auto rounded-s border border-line bg-panel">
                  {visibleFiles.map(f => {
                    const on = chosen.includes(f.path)
                    return (
                      <li key={f.path} className={`flex items-center gap-1.5 px-1.5 h-7 ${on ? 'bg-cher-soft' : 'hover:bg-sunk'}`}>
                        <input type="checkbox" className="accent-[var(--cherenkov)]" checked={on} onChange={() => toggleFile(f.path)}
                          disabled={!on && chosen.length >= MAX_FILES} aria-label={`Overlay ${f.path}`} />
                        <button className="font-code text-[12px] text-ink truncate text-left flex-1 cursor-pointer" onClick={() => setChosen([f.path])} title={`Show only ${f.path}`}>{f.name}</button>
                      </li>
                    )
                  })}
                </ul>
                <p className="mt-1 text-2xs text-ink-3">Click a name to show it alone; tick up to {MAX_FILES} to overlay.</p>
              </section>
            )}
            <section>
              <label className="block text-xs font-medium text-ink mb-1.5" htmlFor="csvplot-x">X axis</label>
              <select id="csvplot-x" className="field h-8" value={x} onChange={e => setX(e.target.value)} disabled={!numeric.length}>
                {numeric.map(n => <option key={n} value={n}>{n}</option>)}
              </select>
            </section>
            <section>
              <div className="flex items-baseline mb-1.5">
                <h3 className="text-xs font-medium text-ink">Y axis</h3>
                <span className="ml-auto text-2xs text-ink-3">up to {perFile}{chosen.length > 1 ? ' per file' : ''}</span>
              </div>
              <ul className="max-h-64 overflow-auto rounded-s border border-line bg-panel">
                {numeric.filter(n => n !== x).map(n => {
                  const on = shownYs.includes(n)
                  return (
                    <li key={n}>
                      <label className={`flex items-center gap-1.5 px-1.5 h-7 cursor-pointer ${on ? 'bg-cher-soft' : 'hover:bg-sunk'}`}>
                        <input type="checkbox" className="accent-[var(--cherenkov)]" checked={on} onChange={() => toggleY(n)} disabled={!on && shownYs.length >= perFile} />
                        <span className="font-code text-[12px] text-ink truncate" title={n}>{n}</span>
                      </label>
                    </li>
                  )
                })}
              </ul>
              {unplottable.length > 0 && (
                <p className="mt-1 text-2xs text-ink-3" title={unplottable.map(c => c.name).join(', ')}>
                  {unplottable.length} column{unplottable.length > 1 ? 's' : ''} without numbers not listed ({unplottable.slice(0, 3).map(c => c.name).join(', ')}{unplottable.length > 3 ? ', ...' : ''}).
                </p>
              )}
            </section>
            <section>
              <h3 className="text-xs font-medium text-ink mb-1.5">Style</h3>
              <div className="inline-flex items-center rounded-s border border-line p-0.5 bg-panel" role="group" aria-label="Plot style">
                <button aria-pressed={!asPoints} onClick={() => setPoints(false)}
                  className={`inline-flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] text-xs cursor-pointer ${!asPoints ? 'bg-cher text-on-cher' : 'text-ink-2 hover:bg-sunk'}`}>
                  <ChartLine size={13} aria-hidden />Lines</button>
                <button aria-pressed={asPoints} onClick={() => setPoints(true)}
                  className={`inline-flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] text-xs cursor-pointer ${asPoints ? 'bg-cher text-on-cher' : 'text-ink-2 hover:bg-sunk'}`}>
                  <ChartScatter size={13} aria-hidden />Points</button>
              </div>
              <div className="mt-2 flex flex-col gap-1">
                <label className="inline-flex items-center gap-2 text-xs text-ink cursor-pointer"><input type="checkbox" className="accent-[var(--cherenkov)]" checked={logX} onChange={e => setLogX(e.target.checked)} />Log x</label>
                <label className="inline-flex items-center gap-2 text-xs text-ink cursor-pointer"><input type="checkbox" className="accent-[var(--cherenkov)]" checked={logY} onChange={e => setLogY(e.target.checked)} />Log y</label>
              </div>
            </section>
            <section className="text-2xs text-ink-3 flex flex-col gap-1 mt-auto">
              {sources.length > 0 && <p className="tabular-nums">{aligned.x.length.toLocaleString()} points</p>}
              {aligned.dropped > 0 && <p className="text-warn">{aligned.dropped.toLocaleString()} values not drawn (missing{logX || logY ? ', or zero or negative on a log axis' : ''}).</p>}
              {thinned.map(({ p, l }) => <p key={p} className="text-warn">{byPath.get(p)?.name}: 1 row in {l.step} of {l.total.toLocaleString()} shown (file too large to plot whole).</p>)}
            </section>
          </aside>
          <section className="min-w-0 min-h-0 flex flex-col p-3 gap-2">
            {errs.map(p => <p key={p} className="text-xs text-bad">Could not read {p}: {errors[p]}</p>)}
            <div className="relative flex-1 min-h-0">
              <div ref={wrap} className="absolute inset-0 overflow-hidden" />
              {(pending || !aligned.x.length || !aligned.series.length) && (
                <div className="absolute inset-0 grid place-items-center text-sm text-ink-2">
                  {pending ? 'Reading the file...'
                    : !numeric.length && sources.length ? 'This file has no numeric columns to plot.'
                    : numeric.length < 2 && sources.length ? 'This file has only one numeric column; pick a file with two or more.'
                    : !shownYs.length ? 'Tick a column for the y axis.'
                    : sources.length ? 'Nothing to draw: every value is missing or cannot go on a log axis.' : ''}
                </div>
              )}
            </div>
            <div ref={legend} className="min-h-[24px] max-h-24 overflow-auto" aria-live="off" />
          </section>
        </div>
      </div>
    </div>
  )
}

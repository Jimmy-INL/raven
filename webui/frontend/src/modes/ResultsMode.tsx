// Results: what a run produced, for any run folder. A run bar says which folder is shown, how it got
// there and which deck wrote it (and warns when that is not the deck being edited); a picker opens this
// deck's last run, a recent run, or any folder. Two tabs over the same folder:
//   Plots       the output dashboard (DashboardFrame), without its own run bar: this one is the run control
//   Data files  every file in the folder (CSV, text, PDF ...) with a quick plot of printed CSVs
// Looking at results never changes the deck.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import {
  ArrowUp, BarChart3, ChevronDown, Clock, FileText, Folder, FolderOpen, History, RefreshCw, Search, SquareTerminal, TriangleAlert, X,
} from 'lucide-react'
import { api, folderOutputs, runOutputs, type FolderOutputs, type ResultDirs, type ResultRun, type RunSummary } from '../lib/api'
import { useDeck } from '../lib/store'
import { baseName, deckWorkingDir, describeShown, filterRuns, recall, samePath, useResults, type ResultsShown, type ResultsTab } from '../lib/results'
import DashboardFrame, { type DashboardShown } from './DashboardFrame'
import Outputs from './Outputs'

const when = (t: number) => {
  const m = (Date.now() / 1000 - t) / 60
  const ago = m < 1 ? 'just now' : m < 60 ? `${Math.round(m)} min ago` : m < 1440 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} d ago`
  return { ago, at: new Date(t * 1000).toLocaleString() }
}

/** the open deck's newest Studio run of this session, else the folder its WorkingDir names */
async function thisDecksRun(runs: RunSummary[]): Promise<ResultsShown | null> {
  const { deck, deckName, deckDir } = useDeck.getState()
  const mine = runs.filter(r => r.name === deckName && r.status !== 'queued').sort((a, b) => b.started - a.started)[0]
  if (mine) {
    const folder = await api.outputs(mine.id).then(o => o.folder).catch(() => null)
    if (folder) return { folder, source: 'deck', runId: mine.id, runName: mine.name, finished: mine.status === 'running' ? null : mine.started + mine.elapsed }
  }
  const wd = deckWorkingDir(deck, deckDir)
  return wd ? { folder: wd, source: 'deck' } : null
}

export default function ResultsMode({ runs }: { runs: RunSummary[] }) {
  const deck = useDeck(s => s.deck)
  const deckName = useDeck(s => s.deckName)
  const deckDir = useDeck(s => s.deckDir)
  const setMode = useDeck(s => s.setMode)
  const { shown, forDeck, frame, tab, open, setTab } = useResults()
  const [info, setInfo] = useState<FolderOutputs | null>(null)
  const [missing, setMissing] = useState<string | null>(null)
  const [reload, setReload] = useState(0)
  const [browsing, setBrowsing] = useState(false)
  const [counted, setCounted] = useState<DashboardShown | null>(null)   // what the dashboard found in its folder

  // another deck was opened since: show what was last viewed with it (or nothing)
  useEffect(() => { if (forDeck !== deckName) open(recall(deckName), deckName) }, [forDeck, deckName, open])

  useEffect(() => {
    setInfo(null); setMissing(null)
    if (!shown) return
    let live = true
    const notThere = shown.source === 'run' || shown.source === 'deck'
      ? 'RAVEN has not written this working directory: the run made no files here.' : 'This folder does not exist (any more).'
    // a folder not written yet is an answer (exists false), not an error; a 404 is a bad folder name
    api.resultFiles(shown.folder).then(r => { if (live) { setInfo(r); if (r.exists === false) setMissing(notThere) } })
      .catch(e => { if (live) setMissing(String(e).startsWith('Error: 404') ? notThere : String(e)) })
    return () => { live = false }
  }, [shown?.folder, reload])   // eslint-disable-line react-hooks/exhaustive-deps

  const openDeck = useMemo(() => ({ deckName, deckDir, workingDir: deckWorkingDir(deck, deckDir) }), [deck, deckName, deckDir])
  const label = shown ? describeShown(shown, info, openDeck) : null
  const go = (s: ResultsShown | null) => { if (s) open(s, deckName) }
  const goDeck = async () => go(await thisDecksRun(runs))
  const canDeck = runs.some(r => r.name === deckName) || !!openDeck.workingDir

  // the dashboard says what it shows; when it moved to another folder by itself, follow it without
  // reloading the iframe
  const onShown = useCallback((d: DashboardShown) => {
    setCounted(d)
    const run = d.run
    const s = useResults.getState().shown
    if (!s || samePath(run, s.folder) || samePath(run, info?.folder)) return
    useResults.getState().open({ folder: run, source: 'dashboard' }, useDeck.getState().deckName, { keepFrame: true })
  }, [info?.folder])

  const run = shown?.runId ? runs.find(r => r.id === shown.runId) : undefined
  const source = useMemo(() => shown ? (run ? runOutputs(run) : folderOutputs(shown.folder)) : null,
    // a run's source changes when it stops being written
    [shown?.folder, run?.id, run?.status])   // eslint-disable-line react-hooks/exhaustive-deps

  const finished = shown?.finished ?? null
  const plots = counted && shown && (samePath(counted.run, shown.folder) || samePath(counted.run, info?.folder)) && counted.plots !== null ? counted : null
  const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? '' : 's'}`
  const stamp = finished ? { what: 'finished', ...when(finished) } : info?.modified ? { what: 'files from', ...when(info.modified) } : null
  return (
    <div className="flex flex-col h-full min-h-0" data-view="results">
      <div className="flex items-center gap-3 min-h-12 px-4 py-1.5 border-b border-line bg-panel">
        <RunPicker runs={runs} canDeck={canDeck} onDeck={goDeck} onPick={go} onBrowse={() => setBrowsing(true)} current={shown?.folder ?? null} />
        {shown && label ? (
          <div className="min-w-0 flex-1 flex flex-col justify-center" aria-label="Shown run">
            <div className="flex items-center gap-2 min-w-0">
              <span className="font-code text-[13px] font-medium text-ink truncate" title={shown.folder}>{baseName(shown.folder)}</span>
              <span className="chip bg-sunk text-ink-2" data-testid="results-how">{label.how}</span>
              {label.writer && <span className="text-xs text-ink-2 whitespace-nowrap">written by <span className="font-code text-ink">{label.writer}</span></span>}
              {plots && <span className="chip bg-sunk text-ink-2 whitespace-nowrap" data-testid="results-plots">{plural(plots.plots!, 'plot')}{plots.kinds !== null && ` · ${plural(plots.kinds, 'kind')}`}</span>}
              {stamp && <span className="flex items-center gap-1 text-xs text-ink-2 whitespace-nowrap" title={stamp.at}><Clock size={12} aria-hidden />{stamp.what} {stamp.ago}</span>}
            </div>
            <span className="text-2xs text-ink-3 font-code truncate" title={shown.folder}>{info?.folder ?? shown.folder}</span>
          </div>
        ) : <span className="flex-1 text-sm text-ink-2">No run folder open.</span>}
        {shown && (
          <div className="flex items-center rounded-s border border-line p-0.5 bg-panel shrink-0" role="tablist" aria-label="Results view">
            {([['plots', 'Plots', BarChart3], ['data', 'Data files', FileText]] as [ResultsTab, string, typeof BarChart3][]).map(([id, text, Icon]) => (
              <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}
                className={`inline-flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] text-xs cursor-pointer ${tab === id ? 'bg-cher text-on-cher' : 'text-ink-2 hover:bg-sunk'}`}>
                <Icon size={13} aria-hidden />{text}</button>
            ))}
          </div>
        )}
        {shown && <button className="icon-btn shrink-0" onClick={() => setReload(n => n + 1)} aria-label="Reload this folder" title="Reload this folder"><RefreshCw size={15} aria-hidden /></button>}
      </div>
      {label?.mismatch && (
        <div className="flex items-center gap-2 px-4 py-1.5 border-b border-warn/30 bg-warn-soft text-xs text-ink" role="status" data-testid="results-mismatch">
          <TriangleAlert size={13} className="text-warn shrink-0" aria-hidden />{label.mismatch}
          {canDeck && <button className="ml-1 underline text-ink cursor-pointer" onClick={goDeck}>Show this deck's last run</button>}
        </div>
      )}
      <div className="flex-1 min-h-0 relative">
        {!shown ? <Empty canDeck={canDeck} onDeck={goDeck} onBrowse={() => setBrowsing(true)} onBuild={() => setMode('canvas')} />
          : missing ? <div className="absolute inset-0 grid place-items-center text-sm text-ink-2 px-6 text-center">{missing}<br /><span className="text-xs text-ink-3 font-code">{shown.folder}</span></div>
          : tab === 'data' ? (source && <Outputs key={source.key} source={source} />)
          : frame && <DashboardFrame folder={frame} reload={reload} onShown={onShown} />}
      </div>
      <AnimatePresence>{browsing && <FolderBrowser start={shown?.folder ?? openDeck.workingDir ?? ''} onClose={() => setBrowsing(false)} onOpen={f => { setBrowsing(false); go({ folder: f, source: 'browse' }) }} />}</AnimatePresence>
    </div>
  )
}

function Empty({ canDeck, onDeck, onBrowse, onBuild }: { canDeck: boolean; onDeck: () => void; onBrowse: () => void; onBuild: () => void }) {
  return (
    <div className="absolute inset-0 grid place-items-center p-6">
      <div className="max-w-md text-center">
        <BarChart3 size={28} className="mx-auto text-ink-3" aria-hidden />
        <h2 className="mt-2 panel-title">Open a run folder to see its results</h2>
        <p className="mt-1 text-sm text-ink-2">After a run finishes, Results opens on its folder by itself. To look at an older run, pick it from the recent runs or browse to its folder. The deck you are editing is not changed.</p>
        <div className="mt-4 flex items-center justify-center gap-2">
          <button className="btn-line" onClick={onDeck} disabled={!canDeck} title={canDeck ? undefined : 'Run this deck first (or open it from its folder)'}><History size={14} aria-hidden />This deck's last run</button>
          <button className="btn-line" onClick={onBrowse}><FolderOpen size={14} aria-hidden />Browse…</button>
          <button className="btn-quiet" onClick={onBuild}>Back to the canvas</button>
        </div>
      </div>
    </div>
  )
}

function RunPicker({ runs, canDeck, onDeck, onPick, onBrowse, current }: {
  runs: RunSummary[]; canDeck: boolean; onDeck: () => void; onPick: (s: ResultsShown) => void; onBrowse: () => void; current: string | null
}) {
  const [openMenu, setOpenMenu] = useState(false)
  const [recent, setRecent] = useState<ResultRun[] | null>(null)
  const [query, setQuery] = useState('')
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!openMenu) return
    setRecent(null)
    api.resultRuns().then(r => setRecent(r.runs)).catch(() => setRecent([]))
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpenMenu(false) }
    const esc = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpenMenu(false) }
    window.addEventListener('pointerdown', away)
    window.addEventListener('keydown', esc)
    return () => { window.removeEventListener('pointerdown', away); window.removeEventListener('keydown', esc) }
  }, [openMenu, runs.length])
  const shownRuns = useMemo(() => filterRuns(recent ?? [], query), [recent, query])
  const close = () => setOpenMenu(false)
  return (
    <div ref={box} className="relative shrink-0">
      <button className="btn-line" onClick={() => setOpenMenu(o => !o)} aria-haspopup="menu" aria-expanded={openMenu}>
        <FolderOpen size={14} aria-hidden />Open run<ChevronDown size={13} className="text-ink-3" aria-hidden />
      </button>
      {openMenu && (
        <div role="menu" aria-label="Open a run folder" className="absolute left-0 top-full mt-1.5 z-40 w-[460px] max-w-[calc(100vw-32px)] rounded-m border border-line bg-panel shadow-lift overflow-hidden">
          <button role="menuitem" className="w-full flex items-center gap-2 px-3 py-2 text-left text-sm hover:bg-sunk cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            disabled={!canDeck} onClick={() => { close(); onDeck() }}>
            <History size={14} className="text-cher shrink-0" aria-hidden />This deck's last run
            {!canDeck && <span className="ml-auto text-2xs text-ink-3">run it first</span>}
          </button>
          <div className="border-t border-line px-3 pt-2 pb-1.5">
            <h3 className="text-2xs font-semibold text-ink-2 mb-1.5">Recent runs</h3>
            <label className="relative block">
              <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-3" aria-hidden />
              <input className="field pl-8 h-8" placeholder="Filter by name, folder or deck" value={query} onChange={e => setQuery(e.target.value)} aria-label="Filter recent runs" autoFocus />
            </label>
          </div>
          <div className="max-h-[46vh] overflow-auto px-1.5 pb-1.5">
            {recent === null && <p className="px-2 py-2 text-xs text-ink-3">Looking for run folders…</p>}
            {recent && !shownRuns.length && <p className="px-2 py-2 text-xs text-ink-3">{recent.length ? 'No run matches the filter.' : 'No run folders with figures found. Use Browse to open any folder.'}</p>}
            {shownRuns.map(r => (
              <button key={r.path} role="menuitem" aria-current={r.path === current} title={r.path}
                className={`w-full flex items-start gap-2 px-2 py-1.5 rounded-s text-left cursor-pointer ${r.path === current ? 'bg-cher-soft' : 'hover:bg-sunk'}`}
                onClick={() => { close(); onPick({ folder: r.path, source: 'recent', finished: null }) }}>
                {r.studio ? <SquareTerminal size={14} className="mt-0.5 text-cher shrink-0" aria-hidden /> : <Folder size={14} className="mt-0.5 text-ink-3 shrink-0" aria-hidden />}
                <span className="min-w-0 flex-1">
                  <span className="flex items-center gap-1.5"><span className="font-code text-[12.5px] text-ink truncate">{r.name}</span>
                    {r.deck && r.deck !== r.name && <span className="text-2xs text-ink-3 truncate">{r.deck}</span>}</span>
                  <span className="block text-2xs text-ink-3 font-code truncate">{r.path}</span>
                </span>
                <span className="text-2xs text-ink-3 whitespace-nowrap tabular-nums">{r.figures} fig · {when(r.modified).ago}</span>
              </button>
            ))}
          </div>
          <button role="menuitem" className="w-full flex items-center gap-2 px-3 py-2 border-t border-line text-left text-sm hover:bg-sunk cursor-pointer" onClick={() => { close(); onBrowse() }}>
            <FolderOpen size={14} className="text-ink-3 shrink-0" aria-hidden />Browse…
          </button>
        </div>
      )}
    </div>
  )
}

function FolderBrowser({ start, onClose, onOpen }: { start: string; onClose: () => void; onOpen: (folder: string) => void }) {
  const reduce = useReducedMotion()
  const [path, setPath] = useState(start)
  const [listing, setListing] = useState<ResultDirs | null>(null)
  const [error, setError] = useState<string | null>(null)
  const browse = (p: string) => api.resultDirs(p).then(r => { setListing(r); setPath(r.path); setError(null) }).catch(() => setError(`No folder ${p}`))
  useEffect(() => { void browse(start).then(() => undefined, () => browse('')) }, [start])   // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  const t = reduce ? { duration: 0 } : { duration: 0.14 }
  return (
    <motion.div className="fixed inset-0 z-[60] grid place-items-center bg-[color-mix(in_srgb,var(--ink)_28%,transparent)] p-4"
      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={t} onClick={onClose}>
      <motion.div role="dialog" aria-label="Browse to a run folder" className="w-full max-w-2xl rounded-l border border-line bg-panel shadow-lift overflow-hidden"
        initial={reduce ? false : { y: 10, scale: 0.98 }} animate={{ y: 0, scale: 1 }} transition={t} onClick={e => e.stopPropagation()}>
        <div className="flex items-start gap-3 px-5 pt-4 pb-3 border-b border-line">
          <FolderOpen size={18} className="mt-0.5 text-cher shrink-0" aria-hidden />
          <div className="flex-1 min-w-0">
            <h2 className="text-md font-semibold text-ink" style={{ fontStretch: '90%' }}>Open a run folder</h2>
            <p className="mt-0.5 text-xs text-ink-2">Any folder RAVEN wrote to. Its plots open in the dashboard and its data files in Data files; nothing in it is changed.</p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="Close"><X size={16} /></button>
        </div>
        <div className="px-5 pt-3 pb-2">
          <div className="flex gap-2">
            <button className="btn-line" disabled={!listing?.parent} onClick={() => listing?.parent && browse(listing.parent)} aria-label="Parent folder"><ArrowUp size={14} aria-hidden />Up</button>
            <input className="field-code flex-1 min-w-0" value={path} onChange={e => setPath(e.target.value)} onKeyDown={e => e.key === 'Enter' && browse(path)} aria-label="Folder path" spellCheck={false} />
            <button className="btn-line" onClick={() => browse(path)}>Go</button>
          </div>
          {error && <p className="mt-1.5 text-xs text-bad">{error}</p>}
        </div>
        <div className="max-h-[40vh] overflow-auto px-3 pb-2">
          {listing?.dirs.map(d => (
            <button key={d.path} className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-s text-left text-sm hover:bg-sunk cursor-pointer" onClick={() => browse(d.path)} onDoubleClick={() => onOpen(d.path)}>
              <Folder size={14} className="text-ink-3 shrink-0" aria-hidden /><span className="truncate">{d.name}</span>
              {d.figures > 0 && <span className="ml-auto chip bg-cher-soft text-cher">{d.figures} figure{d.figures === 1 ? '' : 's'}</span>}
            </button>
          ))}
          {listing && !listing.dirs.length && <p className="px-2.5 py-2 text-xs text-ink-3">No folders inside.</p>}
        </div>
        <div className="flex items-center gap-2 px-5 py-3 border-t border-line">
          <span className="text-xs text-ink-2 truncate">{listing ? (listing.figures ? `${listing.figures} figure${listing.figures === 1 ? '' : 's'} in this folder` : 'No figures directly in this folder (data files may still be there)') : '…'}</span>
          <span className="flex-1" />
          <button className="btn-quiet" onClick={onClose}>Cancel</button>
          <button className="btn-primary" disabled={!listing} onClick={() => listing && onOpen(listing.path)}>Open this folder</button>
        </div>
      </motion.div>
    </motion.div>
  )
}

/** "Run finished" toast with one action (back to the log, or open the results) */
export function ResultsNotice() {
  const notice = useResults(s => s.notice)
  const setNotice = useResults(s => s.setNotice)
  const setMode = useDeck(s => s.setMode)
  const reduce = useReducedMotion()
  useEffect(() => {
    if (!notice) return
    const t = setTimeout(() => setNotice(null), 9000)
    return () => clearTimeout(t)
  }, [notice, setNotice])
  return (
    <div className="fixed bottom-4 inset-x-4 z-50 flex justify-center pointer-events-none" role="status" aria-live="polite">
    <AnimatePresence>
      {notice && (
        <motion.div data-testid="results-notice"
          className="pointer-events-auto flex items-center gap-3 min-w-0 max-w-full rounded-m border border-line bg-panel shadow-lift pl-4 pr-1.5 py-1.5 text-sm text-ink"
          initial={reduce ? false : { opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={reduce ? { opacity: 0, transition: { duration: 0 } } : { opacity: 0, y: 8 }}
          transition={reduce ? { duration: 0 } : { duration: 0.16 }}>
          <span className="truncate">{notice.text}</span>
          <button className="btn-line h-7" onClick={() => { setMode(notice.action === 'log' ? 'run' : 'results'); setNotice(null) }}>
            {notice.action === 'log' ? <><SquareTerminal size={13} aria-hidden />Back to the log</> : <><BarChart3 size={13} aria-hidden />Open in Results</>}
          </button>
          <button className="icon-btn w-7 h-7" onClick={() => setNotice(null)} aria-label="Dismiss"><X size={14} aria-hidden /></button>
        </motion.div>
      )}
    </AnimatePresence>
    </div>
  )
}

// Run console: start RAVEN on the deck, follow its log, see which step is running. The step that is
// running pulses on the canvas, and its wires flow. A run that finishes cleanly opens in Results (its
// working directory); a failed one stays on the log.
import { useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { BarChart3, Check, CircleCheck, CircleStop, FlaskConical, Loader, Play, TriangleAlert, XCircle } from 'lucide-react'
import { useDeck } from '../lib/store'
import { api, type RunSummary } from '../lib/api'
import type { ValidationError } from '../lib/types'
import { toXML } from '../lib/deck'
import { sequenceOf } from '../lib/graph'
import { useInteraction } from '../canvas/interaction'
import { useEnv } from '../shell/EnvStatus'
import { useResults } from '../lib/results'

const STEP_LINE = /-- Beginning (\w+) step "([^"]+)"/g

export function useRunner() {
  const [runs, setRuns] = useState<RunSummary[]>([])
  const [current, setCurrent] = useState<string | null>(null)
  const [log, setLog] = useState('')
  // what Validate found when Run was pressed: the run was not started (Run anyway overrides)
  const [blocked, setBlocked] = useState<ValidationError[] | null>(null)
  const offset = useRef(0)
  const watched = useRef(new Set<string>())    // runs started here, not yet seen to end
  const setRunning = useInteraction(s => s.setRunning)
  useEffect(() => { api.runs().then(setRuns).catch(() => {}) }, [])
  useEffect(() => {
    if (!current) return
    let live = true
    offset.current = 0
    setLog('')
    const tick = async () => {
      try {
        const r = await api.run(current, offset.current)
        if (!live) return
        offset.current = r.log.offset
        if (r.log.text) setLog(l => (l + r.log.text).slice(-400_000))
        setRuns(rs => [r.run, ...rs.filter(x => x.id !== r.run.id)])
        if (r.run.status === 'running' || r.run.status === 'queued') setTimeout(tick, 700)
        else {
          setRunning({ step: null, runId: null })
          void useEnv.getState().refresh(true)   // the env may have been fixed meanwhile
          if (watched.current.delete(r.run.id) && r.run.status === 'done') void showResults(r.run)
        }
      } catch { if (live) setTimeout(tick, 1500) }
    }
    tick()
    return () => { live = false }
  }, [current, setRunning])
  const steps = useMemo(() => Array.from(log.matchAll(STEP_LINE)).map(m => m[2]), [log])
  const run = runs.find(r => r.id === current)
  useEffect(() => {
    if (run?.status === 'running') setRunning({ step: steps[steps.length - 1] ?? null, runId: run.id })
  }, [steps, run?.status, run?.id, setRunning])
  const start = async (ignoreVersions = false, force = false): Promise<void> => {
    const { deck, deckName, deckDir, needsFolder, setFolderAsk, interfaceCheck, setValidation } = useDeck.getState()
    // a deck that loads files by relative path cannot run from a scratch folder: ask where it lives
    if (needsFolder && !deckDir) { setFolderAsk(() => { void start(ignoreVersions, force) }); return }
    const xml = toXML(deck)
    // validate first (the specs, and the Python models against their source): a deck Validate faults
    // would stop RAVEN mid-run, so say so before starting it
    if (!force) {
      try {
        const v = await api.validate(xml, deckDir)
        setValidation(v)
        if (!v.ok) { setBlocked(v.errors); return }
      } catch { /* the validator is unreachable: let RAVEN be the judge */ }
    }
    setBlocked(null)
    const r = await api.startRun(xml, deckName, deckDir, { ignoreVersions, interfaceCheck })
    watched.current.add(r.id)
    setRuns(rs => [r, ...rs])
    setCurrent(r.id)
  }
  return { runs, run, current, setCurrent, log, steps, start, blocked, stop: () => current && api.stopRun(current) }
}

type Runner = ReturnType<typeof useRunner>

/** open Results on a Studio run's working directory; from the Run view it switches there (with a way back) */
export async function openRunResults(run: RunSummary, opts: { switchTo: boolean }): Promise<boolean> {
  const folder = await api.outputs(run.id).then(o => o.folder).catch(() => null)
  if (!folder) return false
  const { deckName, setMode } = useDeck.getState()
  const finished = run.status === 'running' || run.status === 'queued' ? null : run.started + run.elapsed
  useResults.getState().open({ folder, source: 'run', runId: run.id, runName: run.name, finished }, deckName, { tab: 'plots' })
  if (opts.switchTo) setMode('results')
  return true
}
// a run started here just finished cleanly: in the Run view switch to its results, elsewhere offer them
async function showResults(run: RunSummary) {
  const inRun = useDeck.getState().mode === 'run'
  if (!await openRunResults(run, { switchTo: inRun })) return
  useResults.getState().setNotice(inRun
    ? { text: `${run.name} finished. Showing its results.`, action: 'log' }
    : { text: `${run.name} finished.`, action: 'results' })
}

const STATUS = {
  queued: { icon: Loader, cls: 'text-ink-2', label: 'Queued', spin: true },
  running: { icon: Loader, cls: 'text-cher', label: 'Running', spin: true },
  done: { icon: CircleCheck, cls: 'text-ok', label: 'Finished', spin: false },
  failed: { icon: XCircle, cls: 'text-bad', label: 'Failed', spin: false },
  stopped: { icon: CircleStop, cls: 'text-ink-2', label: 'Stopped', spin: false },
}

export default function RunMode({ runner }: { runner: Runner }) {
  const deck = useDeck(s => s.deck)
  const deckDir = useDeck(s => s.deckDir)
  const interfaceCheck = useDeck(s => s.interfaceCheck)
  const sequence = useMemo(() => sequenceOf(deck), [deck])
  const { run, log, steps, runs, setCurrent, current } = runner
  const pre = useRef<HTMLPreElement>(null)
  const [follow, setFollow] = useState(true)
  useEffect(() => { if (follow && pre.current) pre.current.scrollTop = pre.current.scrollHeight }, [log, follow])
  const errors = useMemo(() => log.split('\n').filter(l => /ERROR|Traceback|Error:/.test(l)).slice(-5), [log])
  // RAVEN's library check: '-> WRONG VERSION: lib "numpy" need "2.2" but found "1.26.4"'
  const libraryProblem = useMemo(() => {
    const hits = Array.from(log.matchAll(/WRONG VERSION: lib "([^"]+)" need "([^"]+)" but found "([^"]+)"/g)).map(m => ({ lib: m[1], need: m[2], found: m[3] }))
    return hits.length ? hits : null
  }, [log])
  const s = run ? STATUS[run.status] : null
  // what the run wrote is shown in Results; offer it once there is something to show
  const [outputs, setOutputs] = useState(0)
  useEffect(() => {
    setOutputs(0)
    if (!run) return
    let live = true
    const look = () => api.outputs(run.id).then(o => { if (live) setOutputs(o.files.length) }).catch(() => {})
    void look()
    if (run.status !== 'running' && run.status !== 'queued') return () => { live = false }
    const t = setInterval(look, 3000)
    return () => { live = false; clearInterval(t) }
  }, [run?.id, run?.status])   // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="grid grid-cols-[280px_1fr] h-full min-h-0">
      <aside className="border-r border-line bg-panel flex flex-col min-h-0">
        <div className="px-4 pt-4 pb-3 border-b border-line">
          <h2 className="panel-title">Run sequence</h2>
          <ol className="mt-3 relative">
            {sequence.map((name, i) => {
              const idx = steps.lastIndexOf(name)
              const active = run?.status === 'running' && steps[steps.length - 1] === name
              const done = idx >= 0 && !active || (run?.status === 'done')
              const failedHere = run?.status === 'failed' && steps[steps.length - 1] === name
              return (
                <li key={name} className="flex items-start gap-3 pb-4 last:pb-0 relative">
                  {i < sequence.length - 1 && <span className="absolute left-[9px] top-5 bottom-0 w-px bg-line" />}
                  <span className={`relative z-10 grid place-items-center w-[19px] h-[19px] rounded-full border-2 ${failedHere ? 'border-bad bg-panel' : active ? 'border-cher bg-panel' : done ? 'border-ok bg-ok' : 'border-line-2 bg-panel'}`}>
                    {active && <motion.span className="absolute inset-0 rounded-full border-2 border-cher" animate={{ scale: [1, 1.7], opacity: [0.7, 0] }} transition={{ duration: 1.2, repeat: Infinity }} />}
                    {done && !failedHere && <Check size={11} strokeWidth={3} className="text-[var(--paper)]" aria-hidden />}
                    {failedHere && <XCircle size={11} className="text-bad" aria-hidden />}
                  </span>
                  <span className="min-w-0">
                    <span className="block font-code text-[13px] text-ink">{name}</span>
                    <span className="text-2xs text-ink-2">{failedHere ? 'failed here' : active ? 'running' : done ? 'done' : 'waiting'}</span>
                  </span>
                </li>
              )
            })}
            {!sequence.length && <li className="text-xs text-ink-2">Add a step and put it in the run sequence first.</li>}
          </ol>
        </div>
        <div className="flex-1 min-h-0 overflow-auto px-2 py-2">
          <h3 className="px-2 text-2xs text-ink-3 mb-1">Runs this session</h3>
          {runs.map(r => {
            const st = STATUS[r.status]
            return (
              <button key={r.id} className={`w-full flex items-center gap-2 px-2 h-8 rounded-s text-left cursor-pointer ${r.id === current ? 'bg-cher-soft' : 'hover:bg-sunk'}`} onClick={() => setCurrent(r.id)}>
                <st.icon size={13} className={`${st.cls} ${st.spin ? 'animate-spin' : ''}`} aria-hidden />
                <span className="font-code text-[12px] text-ink truncate">{r.name}</span>
                <span className="ml-auto text-2xs text-ink-3 tabular-nums">{r.elapsed.toFixed(0)}s</span>
              </button>
            )
          })}
        </div>
      </aside>
      <section className="flex flex-col min-h-0">
        <div className="flex items-center gap-3 h-12 px-4 border-b border-line bg-panel">
          {s && run ? (
            <span className={`flex items-center gap-1.5 text-sm font-medium ${s.cls}`}><s.icon size={15} className={s.spin ? 'animate-spin' : ''} aria-hidden />{s.label}
              <span className="text-ink-2 font-normal tabular-nums">{run.elapsed.toFixed(1)}s</span>
              {run.returncode !== null && run.status !== 'done' && <span className="text-ink-2 font-normal">exit code {run.returncode}</span>}
              {run.ignoreVersions && <span className="chip bg-warn-soft text-warn font-normal" title="Started with RAVEN_IGNORE_VERSIONS=1">version check skipped</span>}
              {run.interfaceCheck && <span className="chip bg-cherenkov-soft text-cherenkov font-normal" title="Started with RAVEN's interfaceCheck flag: code inputs were written, the codes were not run">interface check</span>}
            </span>
          ) : <span className="text-sm text-ink-2">RAVEN runs the deck {deckDir ? <>from <code className="font-code text-ink">{deckDir}</code></> : 'in a fresh folder'}.</span>}
          {run && outputs > 0 && (
            <button className="btn-line ml-2" onClick={() => void openRunResults(run, { switchTo: true })} title={`${outputs} output file${outputs === 1 ? '' : 's'} in this run's working directory`}>
              <BarChart3 size={14} aria-hidden />Open in Results
            </button>
          )}
          <label className="ml-auto flex items-center gap-1.5 text-xs text-ink-2 cursor-pointer"><input type="checkbox" checked={follow} onChange={e => setFollow(e.target.checked)} className="accent-[var(--cherenkov)]" />Follow log</label>
          <InterfaceCheckSwitch />
          {run?.status === 'running'
            ? <button className="btn-line text-bad" onClick={runner.stop}><CircleStop size={14} aria-hidden />Stop</button>
            : <button className="btn-primary" onClick={() => runner.start()}><Play size={14} aria-hidden />{interfaceCheck ? 'Check interfaces' : 'Run deck'}</button>}
        </div>
        {runner.blocked ? (
          <div className="mx-4 mt-3 rounded-m border border-bad/30 bg-bad-soft px-4 py-3" role="alert">
            <p className="flex items-center gap-1.5 text-sm font-medium text-bad"><TriangleAlert size={14} aria-hidden />
              Not started: Validate found {runner.blocked.length} problem{runner.blocked.length === 1 ? '' : 's'} RAVEN would stop on</p>
            <ul className="mt-2 space-y-1">
              {runner.blocked.slice(0, 8).map((e, i) => (
                <li key={i} className="text-xs text-ink"><span className="font-code text-ink-2">{e.path}</span> {e.message}</li>
              ))}
              {runner.blocked.length > 8 && <li className="text-xs text-ink-2">and {runner.blocked.length - 8} more, marked on the canvas.</li>}
            </ul>
            <p className="mt-2 text-xs text-ink-2">Fix them and press Run again; they are also marked on the canvas.</p>
            <button className="btn-line mt-2" onClick={() => runner.start(false, true)}><Play size={14} aria-hidden />Run anyway</button>
          </div>
        ) : libraryProblem && run?.status === 'failed' ? (
          <div className="mx-4 mt-3 rounded-m border border-warn/40 bg-warn-soft px-4 py-3">
            <p className="flex items-center gap-1.5 text-sm font-medium text-ink"><TriangleAlert size={14} className="text-warn" aria-hidden />RAVEN did not start: this Python environment has older library versions than this RAVEN requires</p>
            <p className="mt-1 text-xs text-ink-2 max-w-[80ch]">
              The deck was not run, so nothing is wrong with it. RAVEN checks its libraries before starting and stops if any version differs from
              {' '}<code className="font-code">dependencies.xml</code>. To fix it for good, update the environment
              {' '}(<code className="font-code">scripts/establish_conda_env.sh --install</code>). To try the deck now, run it without the check: results come from libraries RAVEN has not been qualified with.
            </p>
            <ul className="mt-2 grid grid-cols-[repeat(auto-fill,minmax(230px,1fr))] gap-x-4 gap-y-0.5">
              {libraryProblem.map(l => (
                <li key={l.lib} className="text-2xs font-code text-ink"><span className="font-medium">{l.lib}</span> <span className="text-ink-2">has {l.found}, needs {l.need}</span></li>
              ))}
            </ul>
            <button className="btn-line mt-3" onClick={() => runner.start(true)}><Play size={14} aria-hidden />Run anyway (skip version check)</button>
          </div>
        ) : errors.length > 0 && run?.status === 'failed' && (
          <div className="mx-4 mt-3 rounded-m border border-bad/30 bg-bad-soft px-3 py-2">
            <p className="flex items-center gap-1.5 text-sm font-medium text-bad"><TriangleAlert size={14} aria-hidden />RAVEN stopped with an error</p>
            <pre className="mt-1 text-2xs font-code text-ink whitespace-pre-wrap">{errors.join('\n')}</pre>
          </div>
        )}
        <pre ref={pre} className="flex-1 min-h-0 overflow-auto m-4 rounded-m border border-line bg-sunk p-3 text-[12px] leading-[18px] font-code text-ink-2 whitespace-pre-wrap"
          onScroll={e => { const el = e.currentTarget; setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 40) }}>
          {log ? log.split('\n').map((l, i) => (
            <div key={i} className={/-- Beginning/.test(l) ? 'text-cher font-medium' : /ERROR|Traceback/.test(l) ? 'text-bad' : /WARNING/.test(l) ? 'text-warn' : ''}>{l || ' '}</div>
          )) : <span className="text-ink-3">{run ? 'Waiting for output…' : 'Press Run deck. The log streams here, and the running step lights up on the canvas.'}</span>}
        </pre>
      </section>
    </div>
  )
}

// RAVEN's interfaceCheck: every code interface writes its input files and RAVEN walks all steps, but
// the external codes are replaced by a no-op. Fast, and catches deck and template mistakes; makes no
// code outputs, so plots of code results stay empty.
function InterfaceCheckSwitch() {
  const on = useDeck(s => s.interfaceCheck)
  const set = useDeck(s => s.setInterfaceCheck)
  return (
    <label className={`flex items-center gap-1.5 h-8 px-2.5 rounded-s border text-xs cursor-pointer select-none ${on ? 'border-cherenkov bg-cherenkov-soft text-cherenkov' : 'border-line text-ink-2 hover:bg-sunk'}`}
      title="RAVEN's interfaceCheck: code interfaces write their inputs, but the codes are not run. Fast; no code outputs.">
      <input type="checkbox" className="sr-only" checked={on} onChange={e => set(e.target.checked)} />
      <FlaskConical size={13} aria-hidden />Interface check
    </label>
  )
}

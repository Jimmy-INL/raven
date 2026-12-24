// Start from a complete study: RAVEN's workflow templates (ravenframework/InputTemplates/Workflows).
// Pick a workflow, answer its form, and the deck opens on the canvas as ordinary blocks with its folder.
// The form is generated from the template's field list, so a new template needs no code here.
import { useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import {
  Activity, ArrowUp, BrainCircuit, ChartScatter, ChevronRight, Crosshair, Dna, FileSpreadsheet, Folder, Grid3x3, Plus, Sigma, Target,
  Trash2, Waypoints, Wand2, X,
} from 'lucide-react'
import { api, type WorkflowData, type WorkflowField, type WorkflowInfo, type WorkflowModel } from '../lib/api'
import { useDeck } from '../lib/store'
import { parseXML } from '../lib/deck'
import { prefillAnswers } from '../lib/companions'
import { workflowStartOf } from '../lib/companionActions'

type Answers = Record<string, unknown>
interface Variable { name: string; distribution: string; params: Record<string, number | string> }
interface Bound { name: string; lower: number | string; upper: number | string; initial: number | string }
interface Constant { name: string; value: number | string }

const ICONS: Record<string, typeof Sigma> = {
  uncertaintyPropagation: Sigma, sensitivity: Activity, designOfExperiments: Grid3x3,
  surrogateTraining: BrainCircuit, surrogateFromData: FileSpreadsheet, sparseGridCollocation: Waypoints,
  optimization: Target, geneticAlgorithm: Dna, bayesianOptimization: Crosshair, clustering: ChartScatter,
}

export function newVariable(info: WorkflowInfo, field: WorkflowField, name = ''): Variable {
  const dist = (field.distributions ?? Object.keys(info.distributions))[0]
  return { name, distribution: dist, params: Object.fromEntries(info.distributions[dist].map(p => [p.name, p.default])) }
}

export function defaultAnswers(info: WorkflowInfo): Answers {
  const out: Answers = {}
  for (const f of info.fields) {
    if (f.kind === 'variables') out[f.name] = info.fields.some(g => g.kind === 'model') ? [] : [newVariable(info, f, 'x1')]
    else if (f.kind === 'bounds') out[f.name] = []
    else if (f.kind === 'constants') out[f.name] = []
    else if (f.kind === 'names') out[f.name] = Array.isArray(f.default) ? (f.default as string[]).join(', ') : ''
    else if (f.kind === 'model' || f.kind === 'data') out[f.name] = ''
    else out[f.name] = f.default ?? ''
  }
  return out
}

// what the model scan found, filled into the empty fields only (the user's edits are kept)
export function applyModel(info: WorkflowInfo, answers: Answers, model: WorkflowModel): Answers {
  const next: Answers = { ...answers, model: model.file }
  for (const f of info.fields) {
    const empty = !answers[f.name] || (Array.isArray(answers[f.name]) && (answers[f.name] as unknown[]).length === 0)
    if (!empty) continue
    if (f.kind === 'variables') next[f.name] = model.inputs.map(n => newVariable(info, f, n))
    else if (f.kind === 'bounds') next[f.name] = model.inputs.map(n => ({ name: n, lower: 0, upper: 1, initial: '' }))
    else if (f.kind === 'names' && f.name === 'outputs') next[f.name] = model.outputs.join(', ')
    else if (f.source === 'outputs' && model.outputs.length) next[f.name] = model.outputs[0]
  }
  return next
}

// a CSV picked from the folder: its last column becomes the output, the others the inputs, in the empty
// fields only (the user's edits are kept)
export function applyData(info: WorkflowInfo, answers: Answers, data: WorkflowData, name: string): Answers {
  const next: Answers = { ...answers, [name]: data.file }
  const split: Record<string, string[]> = { inputs: data.columns.slice(0, -1), outputs: data.columns.slice(-1) }
  for (const f of info.fields) {
    if (f.kind === 'names' && f.name in split && !answers[f.name]) next[f.name] = split[f.name].join(', ')
  }
  return next
}

export default function Workflows({ onClose }: { onClose: () => void }) {
  const [list, setList] = useState<WorkflowInfo[] | null>(null)
  const [wid, setWid] = useState<string | null>(null)
  const [answers, setAnswers] = useState<Answers>({})
  const [dir, setDir] = useState('')
  const [models, setModels] = useState<WorkflowModel[]>([])
  const [datasets, setDatasets] = useState<WorkflowData[]>([])
  const [error, setError] = useState<{ field: string | null; message: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const setDeck = useDeck(s => s.setDeck)
  const setNeedsFolder = useDeck(s => s.setNeedsFolder)
  const deckDir = useDeck(s => s.deckDir)

  useEffect(() => {
    // opened from "Finish as a workflow": start on that template with its pre-filled choices
    const start = workflowStartOf()
    api.workflows().then(l => {
      setList(l)
      const w = (start && l.find(x => x.id === start.id)) || l[0]
      if (w) select(w, start?.id === w.id ? start.prefill : undefined)
    }).catch(() => setList([]))
    if (deckDir) setDir(deckDir)
    else api.deckDirs('').then(r => setDir(r.path)).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  useEffect(() => {
    if (!dir) { setModels([]); setDatasets([]); return }
    const t = setTimeout(() => {
      api.workflowModels(dir).then(setModels).catch(() => setModels([]))
      api.workflowData(dir).then(setDatasets).catch(() => setDatasets([]))
    }, 250)
    return () => clearTimeout(t)
  }, [dir])

  const info = useMemo(() => list?.find(w => w.id === wid) ?? null, [list, wid])
  const categories = useMemo(() => {
    const m = new Map<string, WorkflowInfo[]>()
    for (const w of list ?? []) m.set(w.category, [...(m.get(w.category) ?? []), w])
    return [...m]
  }, [list])

  function select(w: WorkflowInfo, prefill?: Record<string, string>) {
    setWid(w.id)
    setAnswers({ ...defaultAnswers(w), ...prefillAnswers(w, prefill) })
    setError(null)
  }
  const set = (name: string, value: unknown) => {
    setAnswers(a => ({ ...a, [name]: value }))
    if (error?.field === name) setError(null)
  }

  const create = async () => {
    if (!info) return
    setBusy(true)
    const r = await api.buildWorkflow(info.id, answers, dir || null)
      .catch(e => ({ ok: false as const, field: null, message: (e as Error).message }))
    setBusy(false)
    if (!r.ok) { setError({ field: r.field, message: r.message }); return }
    setDeck(parseXML(r.built.xml), { name: r.built.name, dir: r.built.dir })
    setNeedsFolder(true)
    useDeck.getState().setMode('canvas')
    if (r.built.warnings.length) alert(r.built.warnings.join('\n'))
    onClose()
  }

  return (
    <motion.div className="fixed inset-0 z-[60] grid place-items-center bg-[color-mix(in_srgb,var(--ink)_28%,transparent)] p-6"
      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
      <motion.div role="dialog" aria-label="Start from a workflow"
        className="w-full max-w-5xl h-[86vh] flex flex-col rounded-l border border-line bg-panel shadow-lift overflow-hidden"
        initial={{ y: 12, scale: 0.98 }} animate={{ y: 0, scale: 1 }} exit={{ y: 6, scale: 0.99 }}
        transition={{ type: 'spring', stiffness: 520, damping: 38 }} onClick={e => e.stopPropagation()}>
        <div className="flex items-center gap-3 px-5 pt-4 pb-3 border-b border-line">
          <Wand2 size={18} className="text-cher" aria-hidden />
          <div className="flex-1">
            <h2 className="text-md font-semibold text-ink" style={{ fontStretch: '90%' }}>Start from a workflow</h2>
            <p className="text-xs text-ink-2">Pick a study and answer a few questions; the complete deck opens on the canvas, ready to edit or run.</p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="Close"><X size={16} /></button>
        </div>
        <div className="flex-1 min-h-0 flex">
          <nav className="w-72 shrink-0 border-r border-line overflow-auto p-3 space-y-4" aria-label="Workflows">
            {!list && <p className="text-sm text-ink-2 px-2">Loading…</p>}
            {list?.length === 0 && <p className="text-sm text-ink-2 px-2">No workflow templates found in this RAVEN.</p>}
            {categories.map(([category, items]) => (
              <section key={category}>
                <h3 className="px-2 mb-1 text-2xs font-semibold uppercase tracking-wide text-ink-3">{category}</h3>
                {items.map(w => {
                  const Icon = ICONS[w.id] ?? Wand2
                  const on = w.id === wid
                  return (
                    <button key={w.id} onClick={() => select(w)} aria-current={on}
                      className={`w-full text-left flex gap-2.5 rounded-m px-2 py-2 cursor-pointer transition-colors duration-150 ${on ? 'bg-[var(--cherenkov-soft)]' : 'hover:bg-sunk'}`}>
                      <Icon size={16} className={`mt-0.5 shrink-0 ${on ? 'text-cher' : 'text-ink-2'}`} aria-hidden />
                      <span>
                        <span className={`block text-sm font-medium ${on ? 'text-cher' : 'text-ink'}`}>{w.title}</span>
                        <span className="block text-xs text-ink-2 leading-snug">{w.summary}</span>
                      </span>
                    </button>
                  )
                })}
              </section>
            ))}
          </nav>
          {info && (
            <div className="flex-1 min-w-0 flex flex-col">
              <div className="flex-1 min-h-0 overflow-auto px-6 py-5">
                <h3 className="text-lg font-semibold text-ink" style={{ fontStretch: '92%' }}>{info.title}</h3>
                <p className="mt-1 text-sm text-ink-2 max-w-2xl">{info.description}</p>
                <ol className="mt-3 flex flex-wrap items-center gap-1 text-2xs text-ink-2" aria-label="Steps">
                  {info.steps.map((s, i) => (
                    <li key={s} className="flex items-center gap-1">
                      {i > 0 && <ChevronRight size={11} className="text-ink-3" aria-hidden />}
                      <span className="chip bg-sunk font-code">{s}</span>
                    </li>
                  ))}
                </ol>
                <div className="mt-5 space-y-4 max-w-2xl">
                  <FolderField dir={dir} setDir={setDir} />
                  {info.fields.map(f => (
                    <FieldRow key={f.name} field={f} error={error?.field === f.name ? error.message : null}>
                      <FieldInput info={info} field={f} answers={answers} set={set} models={models}
                        onModel={m => setAnswers(a => applyModel(info, a, m))} datasets={datasets}
                        onData={d => setAnswers(a => applyData(info, a, d, f.name))} />
                    </FieldRow>
                  ))}
                </div>
              </div>
              <div className="flex items-center gap-3 px-6 py-3 border-t border-line bg-panel-2">
                <p className="flex-1 text-xs text-[var(--bad)]" role="alert">
                  {error && !info.fields.some(f => f.name === error.field) ? error.message : error ? `Check “${info.fields.find(f => f.name === error.field)?.label}”.` : ''}
                </p>
                <button className="btn-quiet" onClick={() => setAnswers(defaultAnswers(info))}>Reset</button>
                <button className="btn-primary" onClick={create} disabled={busy}>{busy ? 'Building…' : 'Create workflow'}</button>
              </div>
            </div>
          )}
        </div>
      </motion.div>
    </motion.div>
  )
}

function FieldRow({ field, error, children }: { field: WorkflowField; error: string | null; children: React.ReactNode }) {
  return (
    <div>
      <div className="flex items-baseline gap-2">
        <span className="text-sm font-medium text-ink">{field.label}</span>
        {!field.required && <span className="text-2xs text-ink-3">optional</span>}
      </div>
      {field.help && <p className="text-xs text-ink-2 mb-1.5">{field.help}</p>}
      {children}
      {error && <p className="mt-1 text-xs text-[var(--bad)]" role="alert">{error}</p>}
    </div>
  )
}

function FolderField({ dir, setDir }: { dir: string; setDir: (d: string) => void }) {
  const [open, setOpen] = useState(false)
  const [listing, setListing] = useState<Awaited<ReturnType<typeof api.deckDirs>> | null>(null)
  const browse = (p: string) => api.deckDirs(p).then(r => { setListing(r); setDir(r.path) }).catch(() => {})
  return (
    <div>
      <span className="text-sm font-medium text-ink">Deck folder</span>
      <p className="text-xs text-ink-2 mb-1.5">Where the deck lives. The model file and the results folder are relative to it.</p>
      <div className="flex gap-2">
        <input className="field-code" value={dir} onChange={e => setDir(e.target.value)} aria-label="Deck folder" />
        <button className="btn-line" onClick={() => { setOpen(!open); if (!open) void browse(dir) }} aria-expanded={open}>
          <Folder size={14} aria-hidden />Browse
        </button>
      </div>
      {open && listing && (
        <div className="mt-1.5 max-h-44 overflow-auto rounded-m border border-line">
          {listing.parent && (
            <button className="w-full flex items-center gap-2 px-2.5 h-7 text-sm text-ink-2 hover:bg-sunk cursor-pointer" onClick={() => browse(listing.parent!)}>
              <ArrowUp size={13} aria-hidden />..
            </button>
          )}
          {listing.dirs.map(d => (
            <button key={d.path} className="w-full flex items-center gap-2 px-2.5 h-7 text-sm text-ink hover:bg-sunk cursor-pointer" onClick={() => browse(d.path)}>
              <Folder size={13} className="text-ink-3" aria-hidden /><span className="flex-1 text-left truncate">{d.name}</span>
              {d.decks > 0 && <span className="text-2xs text-ink-3 tabular-nums">{d.decks} decks</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

function FieldInput({ info, field, answers, set, models, onModel, datasets, onData }: {
  info: WorkflowInfo; field: WorkflowField; answers: Answers; set: (name: string, value: unknown) => void
  models: WorkflowModel[]; onModel: (m: WorkflowModel) => void
  datasets: WorkflowData[]; onData: (d: WorkflowData) => void
}) {
  const value = answers[field.name]
  const label = { 'aria-label': field.label }
  switch (field.kind) {
    case 'model':
      return <ModelInput value={String(value ?? '')} models={models} set={v => set(field.name, v)} onModel={onModel} />
    case 'data':
      return <DataInput value={String(value ?? '')} datasets={datasets} set={v => set(field.name, v)} onData={onData} />
    case 'variables':
      return <VariablesInput info={info} field={field} rows={(value as Variable[]) ?? []} set={v => set(field.name, v)} />
    case 'bounds':
      return <BoundsInput rows={(value as Bound[]) ?? []} start={field.start !== false} set={v => set(field.name, v)} />
    case 'constants':
      return <ConstantsInput rows={(value as Constant[]) ?? []} set={v => set(field.name, v)} />
    case 'choice':
      return (
        <div className="inline-flex flex-wrap rounded-s border border-line p-0.5 bg-sunk" role="radiogroup" {...label}>
          {field.choices!.map(c => (
            <button key={c.value} role="radio" aria-checked={value === c.value} onClick={() => set(field.name, c.value)}
              className={`h-7 px-2.5 rounded-[5px] text-sm cursor-pointer transition-colors duration-150 ${value === c.value ? 'bg-panel text-cher font-medium shadow-1 ring-1 ring-[var(--cherenkov-soft)]' : 'text-ink-2 hover:text-ink'}`}>
              {c.label}
            </button>
          ))}
        </div>
      )
    case 'bool':
      return <input type="checkbox" checked={!!value} onChange={e => set(field.name, e.target.checked)} {...label} />
    case 'int':
    case 'float':
      return <input className="field-code w-40" type="number" step={field.kind === 'int' ? 1 : 'any'} min={field.min} max={field.max}
        value={String(value ?? '')} onChange={e => set(field.name, e.target.value)} {...label} />
    default: {
      // a field offered from another field's values, e.g. the objective among the outputs
      const options = field.source ? String(answers[field.source] ?? '').split(/[,\s]+/).filter(Boolean) : []
      if (options.length) {
        return (
          <select className="field w-60" value={String(value ?? '')} onChange={e => set(field.name, e.target.value)} {...label}>
            {!options.includes(String(value)) && <option value="">Choose…</option>}
            {options.map(o => <option key={o} value={o}>{o}</option>)}
          </select>
        )
      }
      return <input className="field-code" value={String(value ?? '')} onChange={e => set(field.name, e.target.value)}
        placeholder={field.kind === 'names' ? 'y1, y2' : undefined} {...label} />
    }
  }
}

function ModelInput({ value, models, set, onModel }: {
  value: string; models: WorkflowModel[]; set: (v: string) => void; onModel: (m: WorkflowModel) => void
}) {
  const listId = useRef(`models-${Math.random().toString(36).slice(2)}`).current
  const pick = (v: string) => {
    const m = models.find(x => x.file === v)
    if (m) onModel(m); else set(v)
  }
  const found = models.find(m => m.file === value)
  return (
    <div>
      <input className="field-code" list={listId} value={value} onChange={e => pick(e.target.value)}
        placeholder={models.length ? `${models.length} Python models in this folder` : 'model.py'} aria-label="Model file" />
      <datalist id={listId}>{models.map(m => <option key={m.file} value={m.file}>{`${m.inputs.join(', ')} → ${m.outputs.join(', ')}`}</option>)}</datalist>
      {found && (
        <p className="mt-1 text-xs text-ink-2">
          Reads <span className="font-code text-ink">{found.inputs.join(', ') || '(none found)'}</span>, sets{' '}
          <span className="font-code text-ink">{found.outputs.join(', ') || '(none found)'}</span>.
        </p>
      )}
    </div>
  )
}

function DataInput({ value, datasets, set, onData }: {
  value: string; datasets: WorkflowData[]; set: (v: string) => void; onData: (d: WorkflowData) => void
}) {
  const listId = useRef(`data-${Math.random().toString(36).slice(2)}`).current
  const pick = (v: string) => {
    const d = datasets.find(x => x.file === v)
    if (d) onData(d); else set(v)
  }
  const found = datasets.find(d => d.file === value)
  return (
    <div>
      <input className="field-code" list={listId} value={value} onChange={e => pick(e.target.value)}
        placeholder={datasets.length ? `${datasets.length} CSV files in this folder` : 'data.csv'} aria-label="Data file" />
      <datalist id={listId}>{datasets.map(d => <option key={d.file} value={d.file}>{d.columns.join(', ')}</option>)}</datalist>
      {found && (
        <p className="mt-1 text-xs text-ink-2">
          Columns <span className="font-code text-ink">{found.columns.join(', ')}</span>.
        </p>
      )}
    </div>
  )
}

const cell = 'field-code h-7 px-2'
function RowButton({ onClick, label }: { onClick: () => void; label: string }) {
  return <button className="icon-btn w-7 h-7" onClick={onClick} aria-label={label}><Trash2 size={13} /></button>
}
function AddButton({ onClick, label }: { onClick: () => void; label: string }) {
  return <button className="btn-quiet h-7 px-2 text-xs" onClick={onClick}><Plus size={13} aria-hidden />{label}</button>
}

function VariablesInput({ info, field, rows, set }: {
  info: WorkflowInfo; field: WorkflowField; rows: Variable[]; set: (v: Variable[]) => void
}) {
  const dists = field.distributions ?? Object.keys(info.distributions)
  const update = (i: number, patch: Partial<Variable>) => set(rows.map((r, k) => (k === i ? { ...r, ...patch } : r)))
  const setDist = (i: number, d: string) =>
    update(i, { distribution: d, params: Object.fromEntries(info.distributions[d].map(p => [p.name, rows[i].params[p.name] ?? p.default])) })
  return (
    <div className="space-y-1.5">
      {rows.map((r, i) => (
        <div key={i} className="flex flex-wrap items-center gap-1.5">
          <input className={`${cell} w-28`} value={r.name} placeholder="name" onChange={e => update(i, { name: e.target.value })} aria-label={`Input ${i + 1} name`} />
          <select className="field h-7 w-32 px-2" value={r.distribution} onChange={e => setDist(i, e.target.value)} aria-label={`${r.name || 'input'} distribution`}>
            {dists.map(d => <option key={d}>{d}</option>)}
          </select>
          {info.distributions[r.distribution].map(p => (
            <label key={p.name} className="flex items-center gap-1 text-2xs text-ink-2">
              {p.label}
              <input className={`${cell} w-24`} type="number" step="any" value={String(r.params[p.name] ?? '')}
                onChange={e => update(i, { params: { ...r.params, [p.name]: e.target.value } })} />
            </label>
          ))}
          <RowButton onClick={() => set(rows.filter((_, k) => k !== i))} label={`Remove ${r.name || 'input'}`} />
        </div>
      ))}
      <AddButton onClick={() => set([...rows, newVariable(info, field, `x${rows.length + 1}`)])} label="Add input" />
    </div>
  )
}

function BoundsInput({ rows, start, set }: { rows: Bound[]; start: boolean; set: (v: Bound[]) => void }) {
  const update = (i: number, patch: Partial<Bound>) => set(rows.map((r, k) => (k === i ? { ...r, ...patch } : r)))
  return (
    <div className="space-y-1.5">
      {rows.map((r, i) => (
        <div key={i} className="flex flex-wrap items-center gap-1.5">
          <input className={`${cell} w-28`} value={r.name} placeholder="name" onChange={e => update(i, { name: e.target.value })} aria-label={`Variable ${i + 1} name`} />
          {(start ? ['lower', 'upper', 'initial'] as const : ['lower', 'upper'] as const).map(k => (
            <label key={k} className="flex items-center gap-1 text-2xs text-ink-2">
              {k === 'initial' ? 'Start' : k === 'lower' ? 'Lower' : 'Upper'}
              <input className={`${cell} w-24`} type="number" step="any" value={String(r[k] ?? '')}
                placeholder={k === 'initial' ? 'middle' : undefined} onChange={e => update(i, { [k]: e.target.value })} />
            </label>
          ))}
          <RowButton onClick={() => set(rows.filter((_, k) => k !== i))} label={`Remove ${r.name || 'variable'}`} />
        </div>
      ))}
      <AddButton onClick={() => set([...rows, { name: `x${rows.length + 1}`, lower: 0, upper: 1, initial: '' }])} label="Add variable" />
    </div>
  )
}

function ConstantsInput({ rows, set }: { rows: Constant[]; set: (v: Constant[]) => void }) {
  const update = (i: number, patch: Partial<Constant>) => set(rows.map((r, k) => (k === i ? { ...r, ...patch } : r)))
  return (
    <div className="space-y-1.5">
      {rows.map((r, i) => (
        <div key={i} className="flex items-center gap-1.5">
          <input className={`${cell} w-28`} value={r.name} placeholder="name" onChange={e => update(i, { name: e.target.value })} aria-label={`Fixed input ${i + 1} name`} />
          <input className={`${cell} w-28`} type="number" step="any" value={String(r.value ?? '')} onChange={e => update(i, { value: e.target.value })} aria-label={`${r.name || 'fixed input'} value`} />
          <RowButton onClick={() => set(rows.filter((_, k) => k !== i))} label={`Remove ${r.name || 'fixed input'}`} />
        </div>
      ))}
      <AddButton onClick={() => set([...rows, { name: '', value: 0 }])} label="Add fixed input" />
    </div>
  )
}

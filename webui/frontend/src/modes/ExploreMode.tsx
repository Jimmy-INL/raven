// Explore: a plugin's own input file (not a RAVEN deck) beside the picture it describes, linked both
// ways. Hover a part of the drawing and the characters that define it light up in the text (and
// scroll into view); move the cursor or hover in the text and the parts it defines light up.
// Click a part to pin it. Studio knows nothing about the file: the plugin that recognizes it
// returns the drawing and, per part, the character spans of the input (backend/pluginhooks.py).
// Edits re-run the plugin (debounced); the last good picture stays while the text does not parse.
import { useEffect, useMemo, useRef, useState } from 'react'
import { EditorView, basicSetup } from 'codemirror'
import { xml } from '@codemirror/lang-xml'
import { EditorState, StateEffect, StateField, type Range } from '@codemirror/state'
import { Decoration, type DecorationSet } from '@codemirror/view'
import { AlertTriangle, CheckCircle2, ChevronLeft, ChevronRight, CircleAlert, Pause, Pin, PinOff, Play } from 'lucide-react'
import { useDeck } from '../lib/store'
import { api, type Explorer, type GridView, type Span, type StackView } from '../lib/api'
import SvgCard, { partGroups } from './SvgCard'

// ---- editor highlighting --------------------------------------------------------------------------
const setMarks = StateEffect.define<{ spans: Span[]; related: Span[]; pinned: boolean }>()
const markField = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(deco, tr) {
    deco = deco.map(tr.changes)
    for (const e of tr.effects) {
      if (!e.is(setMarks)) continue
      const doc = tr.state.doc
      const ranges: Range<Decoration>[] = []
      const mark = Decoration.mark({ class: e.value.pinned ? 'xp-mark xp-pinned' : 'xp-mark' })
      const soft = Decoration.mark({ class: 'xp-mark-soft' })
      const strong = new Set(e.value.spans.map(s => s.join(':')))
      const add = (spans: Span[], deco: Decoration) => {
        for (const [line, a, b] of spans) {
          if (line < 1 || line > doc.lines) continue
          const l = doc.line(line)
          const from = Math.min(l.from + a, l.to), to = Math.min(l.from + b, l.to)
          if (to > from) ranges.push(deco.range(from, to))
        }
      }
      add(e.value.spans, mark)
      // the rest of its group (the other tokens that define the same thing), softly
      add(e.value.related.filter(s => !strong.has(s.join(':'))).slice(0, 400), soft)
      deco = Decoration.set(ranges, true)
    }
    return deco
  },
  provide: f => EditorView.decorations.from(f),
})

// which parts a text position belongs to (smallest span first, so a cell wins over its whole map)
// (a repeat token such as "16*20.955" defines several parts with the same span: all of them)
function partsAt(spans: Record<string, Span[]>, line: number, ch: number): string[] {
  const hits: [string, number][] = []
  for (const [id, list] of Object.entries(spans)) {
    for (const [l, a, b] of list) if (l === line && ch >= a && ch <= b) { hits.push([id, b - a]); break }
  }
  hits.sort((x, y) => x[1] - y[1])
  if (!hits.length) return []
  const shortest = hits[0][1]
  return hits.filter(h => h[1] === shortest).map(h => h[0])
}

// ---- colours: categorical slots in fixed order (validated set, see webui/DESIGN.md) ---------------
const SLOTS = 8
const slot = (i: number) => `var(--xp-${(i % SLOTS) + 1})`
const KIND_FILL: Record<string, string> = { fuel: 'var(--xp-fuel)', refl: 'var(--xp-refl)' }

export default function ExploreMode() {
  const file = useDeck(s => s.inputFile)
  const setFile = useDeck(s => s.setInputFile)
  const [data, setData] = useState<Explorer | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const [hover, setHoverIds] = useState<string[]>([])            // part ids from the drawing or the text
  const setHover = (id: string | null) => setHoverIds(id ? [id] : [])
  const [pinned, setPinned] = useState<string | null>(null)
  const [step, setStep] = useState<number | null>(null)       // walkthrough step, when stepping
  const [playing, setPlaying] = useState(false)
  const [layer, setLayer] = useState<Record<string, string>>({})  // view id -> layer id
  const host = useRef<HTMLDivElement>(null)
  const view = useRef<EditorView | null>(null)
  const spansRef = useRef<Record<string, Span[]>>({})
  const fromText = useRef(false)
  const adopted = useRef<string | null>(null)   // the plugin's expanded text, already in the editor

  // run the plugin on open and after edits
  useEffect(() => {
    if (!file) return
    let live = true
    if (adopted.current && file.text === adopted.current) return   // just swapped in the plugin's own text: already explored
    const t = setTimeout(() => {
      api.explore(file.name, file.text).then(r => {
        if (!live) return
        const next = r.explorer
        if (next && !next.views.length && next.issues.some(i => i.level === 'error')) {
          // the text does not parse right now (mid-edit): keep the last picture, show why
          setData(prev => (prev?.views.length ? { ...prev, issues: next.issues } : next))
          setFailed(next.issues.find(i => i.level === 'error')?.message ?? null)
        } else if (next) {
          setData(next); setFailed(null); spansRef.current = next.spans
          // the plugin works on an expanded text (a deck with its includes inlined): show that, since the spans refer to it
          const v = view.current
          if (next.text && v && next.text !== v.state.doc.toString()) {
            adopted.current = next.text
            v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: next.text } })
          }
        }
        else setFailed('No installed plugin recognizes this file any more (check the root element).')
      }).catch(e => live && setFailed(String((e as Error).message).slice(0, 200)))
    }, 250)
    return () => { live = false; clearTimeout(t) }
  }, [file])

  // the editor
  useEffect(() => {
    if (!host.current || !file) return
    const v = new EditorView({
      parent: host.current,
      state: EditorState.create({
        doc: file.text,
        extensions: [
          basicSetup, ...(/\.(xml|i)$/i.test(file.name) ? [xml()] : []), markField,
          EditorView.updateListener.of(u => {
            if (u.docChanged) setFile({ name: file.name, text: u.state.doc.toString() })
            if (u.selectionSet || u.docChanged) {
              const pos = u.state.selection.main.head, line = u.state.doc.lineAt(pos)
              const ids = partsAt(spansRef.current, line.number, pos - line.from)
              fromText.current = true
              setHoverIds(ids)
            }
          }),
          EditorView.domEventHandlers({
            mousemove: (e, v) => {
              const pos = v.posAtCoords({ x: e.clientX, y: e.clientY })
              if (pos == null) return
              const line = v.state.doc.lineAt(pos)
              const ids = partsAt(spansRef.current, line.number, pos - line.from)
              if (ids.length) { fromText.current = true; setHoverIds(ids) }
            },
          }),
        ],
      }),
    })
    view.current = v
    if (new URLSearchParams(location.search).has('e2e')) (window as unknown as { __xpView?: EditorView }).__xpView = v
    return () => { v.destroy(); view.current = null }
    // a new file (by name) gets a new editor; edits keep the same one
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file?.name])

  const steps = data?.steps ?? []
  const current = step != null ? steps[step] : undefined
  const actives = current && !hover.length ? current.ids : pinned ? [pinned] : hover
  const active = actives[0] ?? null

  // ids that light up in the drawing: the active part, its group, and what it links to
  const svgGroups = useMemo(() => partGroups(data?.views ?? []), [data])
  useEffect(() => {
    if (!playing || step == null) return
    const t = setTimeout(() => (step < steps.length - 1 ? setStep(step + 1) : setPlaying(false)), 4200)
    return () => clearTimeout(t)
  }, [playing, step, steps.length])
  // a new file starts clean: no walkthrough step, no pin or hover left over from the last one
  useEffect(() => { setStep(null); setPlaying(false); setPinned(null); setHover(null); adopted.current = null }, [file?.name])  // eslint-disable-line react-hooks/exhaustive-deps
  const lit = useMemo(() => {
    const s = new Set<string>()
    if (!actives.length || !data) return s
    const on = new Set(actives)
    actives.forEach(a => s.add(a))
    const all = data.views.flatMap(v => (v.kind === 'grid' ? v.layers.flatMap(l => l.cells) : v.kind === 'stack' ? v.columns.flatMap(c => c.cells) : []))
    // a hovered cell lights its whole group (every location-23 cell, every cell of bank 4)
    const groups = new Set(all.filter(c => on.has(c.id) && c.group).map(c => c.group!))
    actives.forEach(a => groups.add(a))
    for (const c of all) {
      if (on.has(c.id) || (c.group && groups.has(c.group)) || c.also?.some(x => on.has(x))) s.add(c.id)
    }
    for (const v of data.views) if (v.kind === 'stack') for (const col of v.columns) if (on.has(col.id)) col.cells.forEach(c => s.add(c.id))
    // plugin-drawn views: the parts of the active part's group (from data-group in their SVG)
    const litGroups = new Set([...actives, ...actives.map(a => svgGroups.get(a)).filter((g): g is string => !!g)])
    for (const [part, g] of svgGroups) if (litGroups.has(g) || litGroups.has(part)) s.add(part)
    // positions equivalent under the core symmetry (its orbit), across every layer of the map
    const orbits = new Set(all.filter(c => on.has(c.id) && c.orbit).map(c => c.orbit!))
    for (const c of all) if (c.orbit && orbits.has(c.orbit)) s.add(`orbit:${c.id}`)
    return s
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [actives.join('|'), data, svgGroups])

  // light up the active part's text; scroll to it when the hover came from the drawing
  useEffect(() => {
    const v = view.current
    if (!v) return
    const spans = data ? actives.flatMap(id => data.spans[id] ?? []) : []
    const related = data ? [...lit].flatMap(id => data.spans[id] ?? []) : []
    // a walkthrough step's card: its lines, softly, and the place to scroll to
    const stepLines: Span[] = []
    if (current?.lines && !hover.length) {
      const [a, b] = current.lines
      for (let ln = a; ln <= Math.min(b, v.state.doc.lines); ln++) stepLines.push([ln, 0, v.state.doc.line(ln).length])
    }
    related.push(...stepLines)
    const effects: StateEffect<unknown>[] = [setMarks.of({ spans, related, pinned: !!pinned })]
    const target = spans[0] ?? stepLines[0]
    if (target && !fromText.current) {
      const [line, a] = target
      if (line <= v.state.doc.lines) effects.push(EditorView.scrollIntoView(v.state.doc.line(line).from + a, { y: 'center' }))
    }
    fromText.current = false
    v.dispatch({ effects })
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [actives.join('|'), pinned, data, lit, step])

  if (!file) return <div className="h-full grid place-items-center text-ink-2 text-sm">Open a plugin input file with “Open file…”.</div>

  const props = { lit, active, onHover: (id: string | null) => setHover(id), onPin: (id: string) => setPinned(p => (p === id ? null : id)) }
  const errors = data?.issues.filter(i => i.level !== 'ok') ?? []

  return (
    <div className="h-full flex min-h-0 xp-root">
      <section className="w-[44%] min-w-[360px] flex flex-col border-r border-line min-h-0">
        <div className="flex items-center gap-2 h-9 px-4 border-b border-line bg-panel text-xs">
          <span className="font-code text-ink">{file.name}</span>
          <span className="ml-auto text-ink-3">Hover a value to find it in the drawing</span>
        </div>
        <div ref={host} className="flex-1 min-h-0 overflow-hidden" />
      </section>
      <section className="flex-1 min-w-0 flex flex-col min-h-0 bg-panel-2 relative" onMouseLeave={() => setHover(null)}>
        <header className="px-5 pt-4 pb-3 border-b border-line bg-panel">
          <div className="flex items-baseline gap-3">
            <h2 className="text-[17px] font-semibold text-ink">{data?.title ?? 'Reading the file…'}</h2>
            {data?.subtitle && <span className="text-sm text-ink-2">{data.subtitle}</span>}
            {data && <span className="ml-auto text-xs text-ink-3">drawn by the {data.plugin} plugin</span>}
          </div>
          {data && (
            <dl className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-xs">
              {data.summary.map(s => (
                <div key={s.id} className={`flex gap-1.5 rounded-s px-1 -mx-1 cursor-default ${lit.has(s.id) ? 'bg-cherenkov-soft' : ''}`}
                  onMouseEnter={() => setHover(s.id)} onClick={() => props.onPin(s.id)}>
                  <dt className="text-ink-3">{s.label}</dt><dd className="font-code text-ink">{s.value}</dd>
                </div>
              ))}
            </dl>
          )}
          {failed && <p className="mt-2 text-xs text-bad flex items-center gap-1.5"><AlertTriangle size={13} aria-hidden />{failed} Showing the last picture that worked.</p>}
        </header>
        <div className="flex-1 min-h-0 overflow-auto p-5 space-y-5">
          {data && (
            <div className="rounded-m border border-line bg-panel px-4 py-3 text-sm" role="status">
              {errors.length === 0
                ? <span className="flex items-center gap-2 text-ok"><CheckCircle2 size={15} aria-hidden />{data.issues[0]?.message ?? 'No problems found.'}</span>
                : <ul className="space-y-1.5">{errors.map((i, k) => (
                  <li key={k} className={`flex items-start gap-2 ${i.level === 'error' ? 'text-bad' : 'text-warn'}`}
                    onMouseEnter={() => i.ids[0] && setHover(i.ids[0])} onClick={() => i.ids[0] && props.onPin(i.ids[0])}>
                    <CircleAlert size={15} className="mt-0.5 shrink-0" aria-hidden /><span><b className="font-semibold">{i.level === 'error' ? 'Error' : 'Check'}:</b> {i.message}</span>
                  </li>))}</ul>}
            </div>
          )}
          {data?.views.map(v => v.kind === 'grid'
            ? <GridCard key={v.id} v={v} layerId={layer[v.id] ?? v.layers[0]?.id} setLayer={id => setLayer(l => ({ ...l, [v.id]: id }))} {...props} />
            : v.kind === 'svg'
              ? <SvgCard key={v.id} v={v} layer={current?.view === v.id ? current.layer : undefined} focus={!!pinned || (!!current && !hover.length)} {...props} />
              : <StackCard key={v.id} v={v} {...props} />)}
          {pinned && (
            <button className="btn-quiet text-xs" onClick={() => setPinned(null)}><PinOff size={13} aria-hidden />Unpin</button>
          )}
        </div>
        {steps.length > 0 && (
          <footer className="shrink-0 border-t border-line bg-panel px-4 py-2.5 flex items-center gap-3">
            <button className="btn-line h-8" disabled={step === 0} onClick={() => { setPlaying(false); setStep(s => (s == null ? 0 : Math.max(0, s - 1))) }} aria-label="Previous step"><ChevronLeft size={14} /></button>
            <button className="btn-line h-8" disabled={step === steps.length - 1} onClick={() => { setPlaying(false); setStep(s => (s == null ? 0 : Math.min(steps.length - 1, s + 1))) }} aria-label="Next step"><ChevronRight size={14} /></button>
            <button className="btn-line h-8" onClick={() => { setStep(s => s ?? 0); setPlaying(p => !p) }} aria-pressed={playing}>{playing ? <Pause size={14} /> : <Play size={14} />}{playing ? 'Pause' : 'Walk through'}</button>
            <p className="min-w-0 flex-1 text-sm text-ink" aria-live="polite">
              {current ? <><span className="text-ink-3 tabular-nums mr-2">{(step ?? 0) + 1}/{steps.length}</span><b className="font-semibold">{current.title}.</b> <span className="text-ink-2">{current.caption}</span></>
                : <span className="text-ink-3">{steps.length} steps: press Walk through, or the arrows.</span>}
            </p>
            {current && <button className="btn-quiet text-xs" onClick={() => { setStep(null); setPlaying(false) }}>Done</button>}
          </footer>
        )}
      </section>
    </div>
  )
}

interface PartProps { lit: Set<string>; active: string | null; onHover: (id: string | null) => void; onPin: (id: string) => void }

function Legend({ items, colour }: { items: { key: string; label: string }[]; colour: (key: string) => string }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-ink-2">
      {items.map(i => <li key={i.key} className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-[3px]" style={{ background: colour(i.key) }} aria-hidden />{i.label}</li>)}
    </ul>
  )
}

function GridCard({ v, layerId, setLayer, lit, active, onHover, onPin }: { v: GridView; layerId: string; setLayer: (id: string) => void } & PartProps) {
  const layer = v.layers.find(l => l.id === layerId) ?? v.layers[0]
  const base = v.layers[0]
  const order = new Map(layer.legend.map((l, i) => [l.key, i]))
  const colour = (key: string) => (layer.palette === 'categorical' ? slot(order.get(key) ?? 0) : KIND_FILL[key] ?? 'var(--xp-refl)')
  const size = 34, gap = 2, pad = 26
  const W = pad + v.cols * size, H = pad + v.rows * size
  const tip = active ? [...v.layers.flatMap(l => l.cells)].find(c => c.id === active || c.group === active) : null
  const [showSym, setShowSym] = useState(true)
  const sym = v.symmetry ?? 'full'
  const n = v.rows, cx = pad + (v.cols * size) / 2, cy = pad + (v.rows * size) / 2, half = (n * size) / 2
  const orbitSize = tip?.orbit ? base.cells.filter(c => c.orbit === tip.orbit).length : 0
  // symmetry axes through the centre assembly: mirrors (and diagonals for octant)
  const axes: [number, number, number, number][] = sym === 'full' ? [] : [
    ...(sym !== 'quarter' ? [[cx, cy - half, cx, cy + half] as [number, number, number, number]] : []),
    ...(sym === 'mirror4' || sym === 'octant' ? [[cx - half, cy, cx + half, cy] as [number, number, number, number]] : []),
    ...(sym === 'octant' ? [[cx - half, cy - half, cx + half, cy + half], [cx - half, cy + half, cx + half, cy - half]] as [number, number, number, number][] : []),
  ]
  const wedge = base.cells.filter(c => c.wedge)
  return (
    <article className="rounded-l border border-line bg-panel shadow-1">
      <div className="flex items-center gap-3 px-4 pt-3">
        <h3 className="text-sm font-semibold text-ink">{v.title}</h3>
        <span className="text-xs text-ink-3">{v.rows} × {v.cols}{sym !== 'full' ? ` · ${sym} symmetry` : ''}</span>
        {sym !== 'full' && (
          <label className="flex items-center gap-1.5 text-xs text-ink-2 cursor-pointer">
            <input type="checkbox" checked={showSym} onChange={e => setShowSym(e.target.checked)} className="accent-[var(--cherenkov)]" />Show symmetry
          </label>
        )}
        {v.layers.length > 1 && (
          <div className="ml-auto flex rounded-s border border-line p-0.5 text-xs" role="tablist" aria-label="Map layer">
            {v.layers.map(l => (
              <button key={l.id} role="tab" aria-selected={l.id === layer.id} onClick={() => setLayer(l.id)}
                className={`px-2.5 h-7 rounded-[5px] ${l.id === layer.id ? 'bg-cherenkov text-on-cherenkov' : 'text-ink-2 hover:bg-sunk'}`}>{l.title}</button>
            ))}
          </div>
        )}
      </div>
      {v.note && <p className="px-4 pt-1.5 text-xs text-ink-3">{v.note}</p>}
      <div className="px-4 pt-2 text-xs text-ink-2 h-5">{tip ? `${tip.tip}${orbitSize > 1 ? ` · ${orbitSize} equivalent positions under ${sym} symmetry` : ''}` : 'Hover an assembly; click to pin it.'}</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[640px] mx-auto block px-4" role="img" aria-label={`${v.title}, ${layer.title}`}>
        {v.colLabels.map((l, c) => l && (
          <text key={`c${c}`} x={pad + c * size + size / 2} y={14} textAnchor="middle" className={`xp-axis ${lit.has(l.id) ? 'xp-axis-lit' : ''}`}
            onMouseEnter={() => onHover(l.id)}>{l.text}</text>))}
        {v.rowLabels.map((l, r) => l && (
          <text key={`r${r}`} x={pad - 6} y={pad + r * size + size / 2 + 4} textAnchor="end" className={`xp-axis ${lit.has(l.id) ? 'xp-axis-lit' : ''}`}
            onMouseEnter={() => onHover(l.id)}>{l.text}</text>))}
        {/* symmetry lines under the cells: visible between and around them, never over a number */}
        {showSym && axes.map(([x1, y1, x2, y2], k) => <line key={`a${k}`} x1={x1} y1={y1} x2={x2} y2={y2} className="xp-axis-line" pointerEvents="none" />)}
        {/* the core outline under every layer, so a sparse layer (rod banks) keeps its place */}
        {layer !== base && base.cells.map(c => (
          <rect key={`b${c.id}`} x={pad + c.c! * size + gap / 2} y={pad + c.r! * size + gap / 2} width={size - gap} height={size - gap} rx={4}
            className={`xp-under ${lit.has(c.id) ? 'xp-under-lit' : ''}`} onMouseEnter={() => onHover(c.id)} onClick={() => onPin(c.id)} />))}
        {layer.cells.map(c => {
          const on = lit.has(c.id)
          return (
            <g key={c.id} onMouseEnter={() => onHover(c.id)} onClick={() => onPin(c.id)} className="cursor-pointer">
              <rect x={pad + c.c! * size + gap / 2} y={pad + c.r! * size + gap / 2} width={size - gap} height={size - gap} rx={4}
                fill={colour(c.key)} className={`xp-cell ${on ? 'xp-lit' : ''} ${active && !on ? 'xp-dim' : ''}`} />
              <text x={pad + c.c! * size + size / 2} y={pad + c.r! * size + size / 2 + 4} textAnchor="middle" pointerEvents="none"
                className={c.key === 'refl' ? 'xp-cell-text xp-cell-text-quiet' : 'xp-cell-text'}>{c.text}</text>
            </g>
          )
        })}
        {/* equivalent positions of the hovered one (its symmetry orbit) */}
        {base.cells.filter(c => lit.has(`orbit:${c.id}`) && !lit.has(c.id)).map(c => (
          <rect key={`o${c.id}`} x={pad + c.c! * size + 1} y={pad + c.r! * size + 1} width={size - 2} height={size - 2} rx={5}
            className="xp-orbit" pointerEvents="none" />))}
        {showSym && wedge.map(c => (
          <rect key={`w${c.id}`} x={pad + c.c! * size + gap / 2} y={pad + c.r! * size + gap / 2} width={size - gap} height={size - gap} rx={4}
            className="xp-wedge" pointerEvents="none" />))}
      </svg>
      <div className="px-4 pb-4 pt-2 flex flex-wrap items-center gap-x-5 gap-y-1.5">
        <Legend items={layer.legend} colour={colour} />
        {showSym && sym !== 'full' && (
          <ul className="flex gap-4 text-xs text-ink-2">
            <li className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-[3px] xp-wedge-key" aria-hidden />{v.note?.startsWith('Unfolded') ? 'Written in the file (wedge)' : 'Symmetry wedge'}</li>
            <li className="flex items-center gap-1.5"><span className="w-4 border-t border-dashed border-ink-3" aria-hidden />Symmetry lines</li>
          </ul>
        )}
      </div>
    </article>
  )
}

function StackCard({ v, lit, active, onHover, onPin }: { v: StackView } & PartProps) {
  const total = v.planes.reduce((a, p) => a + p.height, 0) || 1
  const order = new Map(v.legend.map((l, i) => [l.key, i]))
  const colour = (key: string) => slot(order.get(key) ?? 0)
  const H = 380, colW = 46, colGap = 18, left = 56, top = 10
  const W = left + Math.max(1, v.columns.length) * (colW + colGap)
  // planes bottom to top: y of the bottom of plane i
  const ys: number[] = []
  let acc = 0
  for (const p of v.planes) { ys.push(top + H - (acc / total) * H); acc += p.height }
  const yTop = (i: number) => top + H - ((v.planes.slice(0, i + 1).reduce((a, p) => a + p.height, 0)) / total) * H
  const hit = active ? v.columns.flatMap(c => c.cells).find(c => c.id === active) ?? v.planes.find(p => p.id === active) : null
  return (
    <article className="rounded-l border border-line bg-panel shadow-1">
      <div className="flex items-center gap-3 px-4 pt-3">
        <h3 className="text-sm font-semibold text-ink">{v.title}</h3>
        <span className="text-xs text-ink-3">{v.planes.length} planes · {total.toFixed(1)} {v.unit} · to scale, bottom to top</span>
      </div>
      <div className="px-4 pt-2 text-xs text-ink-2 h-5">{hit?.tip ?? 'Hover a zone or a plane; click to pin it.'}</div>
      <svg viewBox={`0 0 ${W} ${H + top + 46}`} className="w-full max-w-[560px] mx-auto block px-4" role="img" aria-label="Axial zones of each assembly type">
        {v.planes.map((p, i) => {
          const y0 = yTop(i), y1 = ys[i]
          return (
            <g key={p.id} onMouseEnter={() => onHover(p.id)} onClick={() => onPin(p.id)} className="cursor-pointer">
              <rect x={0} y={y0} width={left - 8} height={Math.max(1, y1 - y0)} className={`xp-plane ${lit.has(p.id) ? 'xp-plane-lit' : ''}`} />
              {(y1 - y0 > 11 || lit.has(p.id)) && <text x={left - 12} y={(y0 + y1) / 2 + 4} textAnchor="end" className="xp-axis">{p.height.toFixed(1)}</text>}
            </g>
          )
        })}
        {v.columns.map((col, k) => {
          const x = left + k * (colW + colGap)
          return (
            <g key={col.id}>
              {col.cells.map((c, i) => {
                if (i >= v.planes.length) return null
                const y0 = yTop(i), y1 = ys[i], on = lit.has(c.id) || lit.has(col.id)
                return <rect key={c.id} x={x} y={y0 + 0.5} width={colW} height={Math.max(1, y1 - y0 - 1)} rx={2} fill={colour(c.key)}
                  className={`xp-cell cursor-pointer ${on ? 'xp-lit' : ''} ${active && !on ? 'xp-dim' : ''}`}
                  onMouseEnter={() => onHover(c.id)} onClick={() => onPin(c.id)} />
              })}
              <text x={x + colW / 2} y={top + H + 18} textAnchor="middle" className={`xp-col ${lit.has(col.id) ? 'xp-axis-lit' : ''}`}
                onMouseEnter={() => onHover(col.id)} onClick={() => onPin(col.id)}>{col.title}</text>
              <text x={x + colW / 2} y={top + H + 34} textAnchor="middle" className="xp-col-sub">{col.tag}</text>
            </g>
          )
        })}
      </svg>
      <div className="px-4 pb-2 flex flex-wrap gap-2 text-xs">
        {v.columns.map(col => (
          <span key={col.id} className={`rounded-s border px-2 py-1 ${lit.has(col.id) ? 'border-cherenkov bg-cherenkov-soft' : 'border-line'}`}
            onMouseEnter={() => onHover(col.id)} onClick={() => onPin(col.id)}>
            <b className="font-code text-ink">{col.title}</b> <span className="text-ink-2">{col.subtitle}</span>
            {col.facts.length > 0 && <span className="text-ink-3"> · {col.facts.join(' · ')}</span>}
          </span>
        ))}
      </div>
      <div className="px-4 pb-4 pt-2"><Legend items={v.legend} colour={colour} /></div>
      <p className="sr-only"><Pin aria-hidden /> Click any part to keep it highlighted.</p>
    </article>
  )
}

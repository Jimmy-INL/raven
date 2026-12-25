// Right after the user adds a block (palette, quick-add, drop), a small note under the new node:
// "Usually goes with it: MultiRun, Uniform, PointSet  [Add all] [Pick] [x]". It never blocks and never
// adds anything by itself; it goes away on Escape, on the next edit, or when another deck opens.
// Decks opened whole (templates, examples, files) never get one: only an add sets `added`. An insert that
// brought what it uses gets none, and a link the new block already makes is not suggested again.
import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { Sparkles, X } from 'lucide-react'
import { useReactFlow, useViewport } from '@xyflow/react'
import { useDeck } from '../lib/store'
import { useGraph } from '../lib/useGraph'
import { look } from '../lib/blocks'
import { kindLabel, phrase, shareText, splitSuggestions, unsatisfied } from '../lib/companions'
import { addCompanions, useCompanionUi } from '../lib/companionActions'
import { useCompanions } from '../inspector/Companions'
import { NODE_H, NODE_W } from '../lib/layout'

const MAX = 3

export default function CompanionHint() {
  const added = useDeck(s => s.added)
  const hints = useCompanionUi(s => s.hints)
  const graph = useGraph()
  const [id, setId] = useState<string | null>(null)

  // a new add shows the hint for that node; the next edit, another deck or Escape hides it
  useEffect(() => {
    // an insert that brought what it uses has its companions already
    if (!added || !hints || added.withUses) return
    const at = useDeck.getState()
    setId(added.id)
    const stop = useDeck.subscribe((s, prev) => {
      if (s.deck !== at.deck || s.loads !== prev.loads) { setId(null); stop() }
    })
    return stop
  }, [added?.at])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!id) return
    const k = (e: KeyboardEvent) => { if (e.key === 'Escape') setId(null) }
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [id])
  useEffect(() => { if (!hints) setId(null) }, [hints])

  const entity = id ? graph.byId.get(id) : undefined
  const list = useCompanions(entity)
  const top = useMemo(() => (entity ? unsatisfied(splitSuggestions(list ?? []).main, entity.id, graph.refs) : []).slice(0, MAX), [list, entity, graph.refs])
  return (
    <AnimatePresence>
      {entity && top.length > 0 && <Hint key={entity.id} id={entity.id} anchorType={entity.type} top={top} onClose={() => setId(null)} />}
    </AnimatePresence>
  )
}

function Hint({ id, anchorType, top, onClose }: { id: string; anchorType: string; top: ReturnType<typeof splitSuggestions>['main']; onClose: () => void }) {
  const pos = useDeck(s => s.layout[id])
  const vp = useViewport()
  const flow = useReactFlow()
  const reduce = useReducedMotion()
  const [busy, setBusy] = useState(false)
  if (!pos) return null
  const h = flow.getInternalNode(id)?.measured?.height ?? NODE_H
  const w = flow.getInternalNode(id)?.measured?.width ?? NODE_W
  const left = pos.x * vp.zoom + vp.x
  const top0 = (pos.y + h) * vp.zoom + vp.y + 10
  const addAll = async () => {
    setBusy(true)
    try { await addCompanions(id, top.map(s => ({ s }))) } finally { setBusy(false); onClose() }
  }
  const pick = () => {
    useDeck.getState().select(id)
    onClose()
    requestAnimationFrame(() => document.getElementById('companions')?.scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' }))
  }
  return (
    <motion.div role="status" aria-label="Usually goes with it"
      className="absolute z-20 flex items-center gap-2 max-w-[min(560px,calc(100%-24px))] rounded-m border border-line bg-panel pl-2.5 pr-1 py-1 shadow-2 pointer-events-auto"
      style={{ left: Math.max(12, left), top: top0, minWidth: Math.min(w * vp.zoom, 320) }}
      initial={reduce ? false : { opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, transition: { duration: 0.1 } }}
      transition={{ duration: 0.16, ease: [0.2, 0.8, 0.2, 1] }}>
      <Sparkles size={13} className="shrink-0 text-cher" aria-hidden />
      <span className="text-xs text-ink-2 whitespace-nowrap">Usually goes with it:</span>
      <span className="flex items-center gap-1 min-w-0 overflow-hidden">
        {top.map(s => (
          <span key={`${s.relation}/${s.block}/${s.type}/${s.subType ?? ''}`} className="chip bg-sunk text-ink font-code text-[11px]"
            title={`${phrase(s)}, ${shareText(s, anchorType)}`}>
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: look(s.block).hue }} aria-hidden />
            {s.subType ? kindLabel(s) : s.type}
          </span>
        ))}
      </span>
      <span className="flex items-center gap-0.5 shrink-0">
        <button className="h-6 px-2 rounded-s bg-cher text-on-cher text-2xs font-medium hover:brightness-110 cursor-pointer disabled:opacity-50" onClick={addAll} disabled={busy}>
          Add all
        </button>
        <button className="h-6 px-2 rounded-s text-2xs font-medium text-ink-2 hover:text-ink hover:bg-sunk cursor-pointer" onClick={pick}
          title="Choose in the inspector, with the share of RAVEN decks for each">Pick</button>
        <button className="icon-btn w-6 h-6" onClick={onClose} aria-label="Dismiss (Esc)" title="Dismiss (Esc). Turn these off in the inspector."><X size={13} /></button>
      </span>
    </motion.div>
  )
}

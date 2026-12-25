// Entity palette: every type RAVEN registers, grouped by block, searchable. Cards drag onto the
// canvas (or onto an entity, which wires the new one to it); Enter or click adds without dragging.
import { useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion, useMotionValue, useSpring, useTransform, useVelocity } from 'motion/react'
import { ChevronRight, GripVertical, Link2, Search } from 'lucide-react'
import { useSpecs } from '../lib/specs'
import { useDeck } from '../lib/store'
import { look, PALETTE_ORDER, POPULAR, SETTINGS_BLOCKS, TYPE_HINTS } from '../lib/blocks'
import { canvasBridge, useInteraction, type PaletteItem } from '../canvas/interaction'
import { portsFor, resolveWiring, type Entity } from '../lib/graph'
import { getSpec } from '../lib/specs'
import { entitiesOf } from '../lib/graph'
import { useSnippets } from '../lib/snippets'
import { SnippetList, SnippetToggle } from './PaletteSnippets'

interface Card extends PaletteItem { summary: string; popular: boolean; path: string[] }

function useCards(query: string) {
  const blocks = useSpecs(s => s.blocks)
  return useMemo(() => {
    const groups: { block: string; cards: Card[]; folderOrder: string[] }[] = []
    if (!blocks) return groups
    const q = query.trim().toLowerCase()
    // the deck's own sections first: one card each (RunInfo and TestInfo are singletons; a
    // VariableGroups card adds one <Group>)
    const settings: Card[] = SETTINGS_BLOCKS.filter(b => blocks[b]?.settings).map(b => ({
      block: b, type: b === 'VariableGroups' ? 'Group' : b, summary: look(b).role, popular: false, path: [],
    }))
    const sHits = settings.filter(c => !q || `${c.block} ${c.type} deck settings ${c.summary}`.toLowerCase().includes(q))
    if (sHits.length) groups.push({ block: 'Deck settings', cards: sHits, folderOrder: [] })
    for (const block of PALETTE_ORDER) {
      const b = blocks[block]
      if (!b) continue
      const popular = POPULAR[block] ?? []
      const cards: Card[] = []
      for (const type of b.entities) {
        const subs = b.subTyped[type]
        if (subs?.length && type !== 'Plot') {
          // ROM / PostProcessor / Code: a folder per entity type, its subTypes in the manual's groups
          const where = b.subGroups?.[type] ?? {}
          for (const st of subs) cards.push({ block, type, subType: st, summary: b.subSummaries[type]?.[st] ?? '', popular: false, path: [type, ...(where[st] ?? [])] })
        } else {
          cards.push({ block, type, summary: b.summaries[type] || TYPE_HINTS[`${block}/${type}`] || '', popular: popular.includes(type), path: [] })
        }
      }
      const match = (c: Card) => !q || `${c.type} ${c.subType ?? ''} ${block} ${c.path.join(' ')} ${c.summary}`.toLowerCase().includes(q)
      const hits = cards.filter(match)
      const order = new Map(b.entities.map((e, i) => [e, i]))
      const rank = (c: Card) => (b.manualOrder ? order.get(c.type) ?? 99 : (popular.indexOf(c.type) + 1 || 40))
      hits.sort((a, b2) => rank(a) - rank(b2) || (a.subType ?? a.type).localeCompare(b2.subType ?? b2.type))
      if (hits.length) groups.push({ block, cards: hits, folderOrder: b.folderOrder ?? [] })
    }
    return groups
  }, [blocks, query])
}

export default function Palette() {
  const [query, setQuery] = useState('')
  // Everything starts folded (decided by the user, repeatedly: do not unfold anything by default). A click
  // unfolds that block or folder only, not its subfolders. A search opens every folder with a match.
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const groups = useCards(query)
  const blocks = useSpecs(s => s.blocks)
  const searchRef = useRef<HTMLInputElement>(null)
  // the real-deck example counts load on the first unfold or search (a user action), never on deck load
  const loadSnippetCounts = useSnippets(s => s.loadCounts)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === '/' && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement)) { e.preventDefault(); searchRef.current?.focus() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  return (
    <aside className="flex flex-col h-full min-h-0 w-[272px] shrink-0 border-r border-line bg-panel" aria-label="Entity palette">
      <div className="px-3 pt-3 pb-2">
        <div className="flex items-baseline justify-between mb-2">
          <h2 className="panel-title">Add to deck</h2>
          <span className="text-2xs text-ink-3">drag, or double-click</span>
        </div>
        <label className="relative block">
          <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-3" aria-hidden />
          <input ref={searchRef} className="field pl-8 pr-8" placeholder="Search 200+ types" value={query} onChange={e => { setQuery(e.target.value); loadSnippetCounts() }} aria-label="Search entity types" />
          <span className="kbd absolute right-2 top-1/2 -translate-y-1/2">/</span>
        </label>
      </div>
      <div className="flex-1 min-h-0 overflow-auto px-1.5 pb-3">
        {!blocks && <SkeletonGroups />}
        {groups.map(g => {
          const l = look(g.block)
          const Icon = l.icon
          const isOpen = query ? true : open[g.block] ?? false
          const shown = isOpen ? g.cards : []
          return (
            <section key={g.block} className="mb-0.5">
              <button className="sticky top-0 z-10 w-full flex items-center gap-2 h-8 px-2 rounded-s bg-panel hover:bg-sunk cursor-pointer text-left" aria-expanded={isOpen}
                onClick={() => { setOpen(o => ({ ...o, [g.block]: !isOpen })); loadSnippetCounts() }}>
                <ChevronRight size={14} className="text-ink-3 transition-transform duration-150" style={{ transform: isOpen ? 'rotate(90deg)' : undefined }} aria-hidden />
                <Icon size={14} style={{ color: l.hue }} aria-hidden />
                <span className="text-sm font-medium text-ink">{g.block}</span>
                <span className="ml-auto text-2xs text-ink-3 tabular-nums">{g.cards.length}</span>
              </button>
              <AnimatePresence initial={false}>
                {isOpen && (
                  <motion.ul initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.18, ease: [0.2, 0.8, 0.2, 1] }} className="overflow-hidden pl-1 pr-0.5">
                    <CardTree cards={shown} block={g.block} folderOrder={g.folderOrder} searching={!!query} open={open} setOpen={setOpen} />
                  </motion.ul>
                )}
              </AnimatePresence>
            </section>
          )
        })}
      </div>
      <DragGhost />
    </aside>
  )
}

function SkeletonGroups() {
  return (
    <div className="px-2 pt-1 space-y-2" aria-label="Loading RAVEN schema">
      {Array.from({ length: 7 }, (_, i) => <div key={i} className="h-7 rounded-s bg-sunk animate-pulse" style={{ width: `${70 + ((i * 37) % 30)}%` }} />)}
    </div>
  )
}

function PaletteCard({ card, searching }: { card: Card; searching: boolean }) {
  const l = look(card.block)
  const setDragging = useInteraction(s => s.setDragging)
  const start = useRef<{ x: number; y: number; id: number } | null>(null)
  const label = card.subType ?? card.type
  // the real-deck examples of this type: closed until the user opens them
  const [examples, setExamples] = useState(false)
  const settings = SETTINGS_BLOCKS.includes(card.block)

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return
    start.current = { x: e.clientX, y: e.clientY, id: e.pointerId }
    const move = (ev: PointerEvent) => {
      if (!start.current) return
      if (!useInteraction.getState().dragging && Math.hypot(ev.clientX - start.current.x, ev.clientY - start.current.y) > 4) {
        setDragging({ block: card.block, type: card.type, subType: card.subType })
        document.body.style.cursor = 'grabbing'
      }
      if (useInteraction.getState().dragging) trackPointer(ev)
    }
    const up = (ev: PointerEvent) => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
      document.body.style.cursor = ''
      const st = useInteraction.getState()
      if (st.dragging) {
        if (st.overCanvas && canvasBridge.drop) {
          canvasBridge.drop(st.dragging, st.dropNode ? null : canvasBridge.toFlow?.({ x: ev.clientX, y: ev.clientY }) ?? null, st.dropNode?.entityId ?? null)
        }
        setDragging(null)
      }
      start.current = null
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }
  const add = () => canvasBridge.drop?.({ block: card.block, type: card.type, subType: card.subType }, null, useDeck.getState().selected && entitiesOf(useDeck.getState().deck).some(x => x.id === useDeck.getState().selected) ? useDeck.getState().selected : null)
  return (
    <li className="relative group/card" onPointerEnter={settings ? undefined : useSnippets.getState().loadCounts}>
      <button
        className="group w-full flex items-start gap-2 px-2 py-1.5 rounded-s text-left cursor-grab active:cursor-grabbing hover:bg-sunk focus-visible:bg-sunk touch-none select-none"
        onPointerDown={onPointerDown}
        onClick={e => { if (!useInteraction.getState().dragging && e.detail <= 1) { /* click handled on keyboard only */ } }}
        onDoubleClick={add}
        onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); add() } }}
        aria-label={`Add ${label} (${card.block})`}
        title={card.summary}
      >
        <span className="mt-[3px] w-1.5 h-1.5 rounded-full shrink-0" style={{ background: l.hue }} aria-hidden />
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-1.5">
            <span className="font-code text-[12.5px] text-ink truncate">{label}</span>
            {card.subType && <span className="text-2xs text-ink-3">{card.type}</span>}
          </span>
          {card.summary && <span className="block text-2xs text-ink-2 line-clamp-2 leading-[15px]">{card.summary}</span>}
        </span>
        <GripVertical size={14} className="mt-0.5 text-ink-3 opacity-0 group-hover:opacity-100 transition-opacity" aria-hidden />
      </button>
      {!settings && <SnippetToggle kind={card} open={examples} onToggle={() => setExamples(v => !v)} searching={searching} />}
      <AnimatePresence initial={false}>{examples && <SnippetList kind={card} />}</AnimatePresence>
    </li>
  )
}

// ---- drag tracking ------------------------------------------------------------------------------
// Pointer position drives a spring-smoothed ghost; over the canvas we compute where it would land
// and whether it is over an entity it could be wired to.
const pointer = { x: 0, y: 0 }
const listeners = new Set<(p: { x: number; y: number }) => void>()
function trackPointer(ev: PointerEvent) {
  pointer.x = ev.clientX
  pointer.y = ev.clientY
  listeners.forEach(f => f(pointer))
  const st = useInteraction.getState()
  const el = document.elementFromPoint(ev.clientX, ev.clientY)
  const overCanvas = !!el?.closest('[data-canvas]')
  if (!overCanvas) { if (st.overCanvas || st.dropNode) { st.setOverCanvas(false); st.setDropNode(null) } return }
  const nodeEl = el?.closest('.react-flow__node') as HTMLElement | null
  const nodeId = nodeEl?.dataset.id ?? null
  let drop: { entityId: string; label: string } | null = null
  if (nodeId && st.dragging) {
    const deck = useDeck.getState().deck
    const target = entitiesOf(deck).find(e => e.id === nodeId)
    if (target) {
      const created: Entity = { id: '_new', block: st.dragging.block, type: st.dragging.type, name: 'new', subType: st.dragging.subType }
      const tPorts = portsFor(target.block, target.type, getSpec(target.block, target.type, target.subType))
      const cPorts = portsFor(created.block, created.type, getSpec(created.block, created.type, created.subType))
      const w = resolveWiring(target, tPorts, created, cPorts)
      if (w) drop = { entityId: target.id, label: w.from.id === target.id ? `${target.name} / ${w.port.role}` : `new / ${w.port.role} = ${target.name}` }
    }
  }
  if (drop?.entityId !== st.dropNode?.entityId) st.setDropNode(drop)
  st.setOverCanvas(true, canvasBridge.toFlow?.({ x: ev.clientX, y: ev.clientY }) ?? null)
  if (drop) useInteraction.setState({ dropNode: drop })
}

function DragGhost() {
  const dragging = useInteraction(s => s.dragging)
  const dropNode = useInteraction(s => s.dropNode)
  const overCanvas = useInteraction(s => s.overCanvas)
  const x = useMotionValue(pointer.x)
  const y = useMotionValue(pointer.y)
  const sx = useSpring(x, { stiffness: 900, damping: 52, mass: 0.5 })
  const sy = useSpring(y, { stiffness: 900, damping: 52, mass: 0.5 })
  const vx = useVelocity(sx)
  const tilt = useTransform(vx, [-1600, 0, 1600], [-9, 0, 9], { clamp: true })
  const rotate = useSpring(tilt, { stiffness: 400, damping: 30 })
  useEffect(() => {
    const f = (p: { x: number; y: number }) => { x.set(p.x); y.set(p.y) }
    listeners.add(f)
    x.jump(pointer.x); y.jump(pointer.y); sx.jump(pointer.x); sy.jump(pointer.y)
    return () => { listeners.delete(f) }
  }, [dragging, x, y, sx, sy])
  const zoom = overCanvas ? canvasBridge.zoom() : 1
  return (
    <AnimatePresence>
      {dragging && (
        <motion.div key="ghost" className="fixed left-0 top-0 z-[100] pointer-events-none" style={{ x: sx, y: sy, rotate }}>
          <motion.div
            className="rounded-m border bg-panel"
            style={{ width: 232, x: '-50%', y: '-50%', borderColor: look(dragging.block).hue, transformOrigin: 'center' }}
            initial={{ scale: 0.7, opacity: 0 }}
            animate={{ scale: dropNode ? 0.62 : overCanvas ? Math.max(0.6, Math.min(1.05, zoom)) : 0.92, opacity: dropNode ? 0.9 : 0.97, boxShadow: 'var(--shadow-lift)' }}
            exit={{ scale: 0.5, opacity: 0, transition: { duration: 0.14 } }}
            transition={{ type: 'spring', stiffness: 560, damping: 32 }}
          >
            <GhostBody item={dragging} />
          </motion.div>
          <AnimatePresence>
            {dropNode && (
              <motion.div key="hint" className="absolute left-3 top-6 chip bg-cher text-on-cher shadow-2 font-code whitespace-nowrap"
                initial={{ opacity: 0, y: -4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                <Link2 size={11} aria-hidden /> {dropNode.label}
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

function GhostBody({ item }: { item: PaletteItem }) {
  const l = look(item.block)
  const Icon = l.icon
  return (
    <div className="relative flex items-center gap-2.5 pl-3.5 pr-3 py-2.5">
      <div className="absolute left-0 top-0 bottom-0 w-[3px] rounded-l-m" style={{ background: l.hue }} />
      <span className="grid place-items-center w-7 h-7 rounded-s" style={{ background: `color-mix(in srgb, ${l.hue} 14%, transparent)`, color: l.hue }}>
        <Icon size={15} strokeWidth={2.1} aria-hidden />
      </span>
      <div className="min-w-0">
        <div className="font-code text-[13px] font-medium text-ink truncate">{item.subType ?? item.type}</div>
        <div className="text-2xs text-ink-2">{l.noun}{item.subType ? ` / ${item.type}` : ''}</div>
      </div>
    </div>
  )
}

// ---- folders: Models > ROM > scikit-learn > Linear models > Lasso ----------------------------------
interface Folder { name: string; key: string; folders: Folder[]; cards: Card[]; count: number }

function treeOf(cards: Card[], block: string, folderOrder: string[]): Folder {
  const root: Folder = { name: block, key: block, folders: [], cards: [], count: 0 }
  for (const c of cards) {
    let node = root
    node.count++
    for (const name of c.path) {
      let next = node.folders.find(f => f.name === name)
      if (!next) { next = { name, key: `${node.key}/${name}`, folders: [], cards: [], count: 0 }; node.folders.push(next) }
      next.count++
      node = next
    }
    node.cards.push(c)
  }
  const rank = (n: string) => { const i = folderOrder.indexOf(n); return i < 0 ? folderOrder.length : i }
  const sortTree = (f: Folder) => { f.folders.sort((a, b) => rank(a.name) - rank(b.name) || a.name.localeCompare(b.name)); f.folders.forEach(sortTree) }
  // entity-type folders (ROM, PostProcessor) keep the block's order, so only sort below them
  root.folders.forEach(sortTree)
  return root
}

function CardTree({ cards, block, folderOrder, searching, open, setOpen }: {
  cards: Card[]; block: string; folderOrder: string[]; searching: boolean
  open: Record<string, boolean>; setOpen: (f: (o: Record<string, boolean>) => Record<string, boolean>) => void
}) {
  const root = useMemo(() => treeOf(cards, block, folderOrder), [cards, block, folderOrder])
  // the block's own items, in order: plain cards and entity-type folders interleaved as they came
  const items: (Card | Folder)[] = []
  const seen = new Set<string>()
  for (const c of cards) {
    if (!c.path.length) items.push(c)
    else if (!seen.has(c.path[0])) { seen.add(c.path[0]); items.push(root.folders.find(f => f.name === c.path[0])!) }
  }
  return <>{items.map(it => ('key' in it ? <FolderView key={it.key} f={it} depth={1} searching={searching} open={open} setOpen={setOpen} />
    : <PaletteCard key={`${it.type}/${it.subType ?? ''}`} card={it} searching={searching} />))}</>
}

function FolderView({ f, depth, searching, open, setOpen }: {
  f: Folder; depth: number; searching: boolean
  open: Record<string, boolean>; setOpen: (f: (o: Record<string, boolean>) => Record<string, boolean>) => void
}) {
  const isOpen = searching ? true : open[f.key] ?? false
  return (
    <li className="list-none">
      <button className="w-full flex items-center gap-1.5 h-7 pr-2 rounded-s hover:bg-sunk cursor-pointer text-left" style={{ paddingLeft: 4 + (depth - 1) * 12 }}
        aria-expanded={isOpen} onClick={() => setOpen(o => ({ ...o, [f.key]: !isOpen }))}>
        <ChevronRight size={13} className="text-ink-3 transition-transform duration-150 shrink-0" style={{ transform: isOpen ? 'rotate(90deg)' : undefined }} aria-hidden />
        <span className={`truncate ${depth === 1 ? 'font-code text-[12.5px] text-ink' : 'text-xs text-ink-2'}`}>{f.name}</span>
        <span className="ml-auto text-2xs text-ink-3 tabular-nums">{f.count}</span>
      </button>
      <AnimatePresence initial={false}>
        {isOpen && (
          <motion.ul initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.16, ease: [0.2, 0.8, 0.2, 1] }} className="overflow-hidden" style={{ paddingLeft: 10 }}>
            {f.folders.map(sub => <FolderView key={sub.key} f={sub} depth={depth + 1} searching={searching} open={open} setOpen={setOpen} />)}
            {f.cards.map(c => <PaletteCard key={`${c.type}/${c.subType ?? ''}`} card={c} searching={searching} />)}
          </motion.ul>
        )}
      </AnimatePresence>
    </li>
  )
}

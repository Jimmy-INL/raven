// A wire released over empty canvas opens this: only the entity types that fit that wire, most used
// first, filterable by typing. Picking one creates it there, already connected.
import { useEffect, useMemo, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { Search } from 'lucide-react'
import { useSpecs } from '../lib/specs'
import { look, POPULAR } from '../lib/blocks'
import type { Entity, PortSpec } from '../lib/graph'
import type { PaletteItem } from './interaction'

// Blocks that can read an entity of a given block (the reverse of the ports table).
const READERS: Record<string, string[]> = {
  Distributions: ['Samplers', 'Optimizers'],
  DataObjects: ['Steps', 'OutStreams', 'Optimizers', 'Samplers'],
  Models: ['Steps', 'Samplers', 'Optimizers'],
  Samplers: ['Steps', 'Optimizers'],
  Optimizers: ['Steps'],
  Functions: ['Steps', 'Optimizers', 'Samplers'],
  Files: ['Steps'],
  Databases: ['Steps', 'OutStreams'],
  OutStreams: ['Steps'],
  Steps: [],
  Metrics: ['Models'],
}

export function QuickAdd({ screen, from, port, onPick, onClose }: {
  screen: { x: number; y: number }; from: Entity; port: PortSpec | null; onPick: (item: PaletteItem) => void; onClose: () => void
}) {
  const blocks = useSpecs(s => s.blocks)
  const [q, setQ] = useState('')
  const [active, setActive] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => { input.current?.focus() }, [])
  const targetBlocks = port ? port.accepts : READERS[from.block] ?? []
  const items = useMemo(() => {
    const out: (PaletteItem & { summary: string })[] = []
    for (const b of targetBlocks) {
      const summary = blocks?.[b]
      if (!summary) continue
      const popular = POPULAR[b] ?? []
      const types = [...summary.entities].sort((x, y) => (popular.indexOf(x) + 1 || 99) - (popular.indexOf(y) + 1 || 99))
      for (const t of types) out.push({ block: b, type: t, summary: summary.summaries[t] ?? '' })
    }
    const needle = q.trim().toLowerCase()
    return (needle ? out.filter(i => i.type.toLowerCase().includes(needle)) : out).slice(0, 40)
  }, [blocks, targetBlocks, q])
  useEffect(() => setActive(0), [q])
  const W = 300
  const left = Math.min(screen.x + 8, window.innerWidth - W - 12)
  const top = Math.min(screen.y - 20, window.innerHeight - 380)
  return (
    <motion.div role="dialog" aria-label={`Add something ${port ? `for ${port.role}` : `that uses ${from.name}`}`}
      className="fixed z-50 rounded-l border border-line bg-panel shadow-lift overflow-hidden"
      style={{ left, top, width: W }}
      initial={{ opacity: 0, scale: 0.94, y: -6 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.96, transition: { duration: 0.1 } }}
      transition={{ type: 'spring', stiffness: 640, damping: 38 }}
      onKeyDown={e => {
        if (e.key === 'Escape') onClose()
        if (e.key === 'ArrowDown') { e.preventDefault(); setActive(a => Math.min(a + 1, items.length - 1)) }
        if (e.key === 'ArrowUp') { e.preventDefault(); setActive(a => Math.max(a - 1, 0)) }
        if (e.key === 'Enter' && items[active]) onPick(items[active])
      }}>
      <div className="px-3 pt-2.5 pb-2 border-b border-line">
        <p className="text-2xs text-ink-2 mb-1.5">
          {port ? <>New entity for <span className="font-code text-ink">{from.name} / {port.role}</span></> : <>New entity that uses <span className="font-code text-ink">{from.name}</span></>}
        </p>
        <label className="relative block">
          <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-3" aria-hidden />
          <input ref={input} value={q} onChange={e => setQ(e.target.value)} className="field pl-8" placeholder="Filter types" aria-label="Filter entity types" />
        </label>
      </div>
      <ul className="max-h-72 overflow-auto py-1" role="listbox">
        {items.map((it, i) => {
          const l = look(it.block)
          const Icon = l.icon
          return (
            <li key={`${it.block}/${it.type}`} role="option" aria-selected={i === active}>
              <button className={`w-full flex items-start gap-2.5 px-3 py-1.5 text-left cursor-pointer ${i === active ? 'bg-cher-soft' : 'hover:bg-sunk'}`}
                onMouseEnter={() => setActive(i)} onClick={() => onPick(it)}>
                <Icon size={14} className="mt-0.5 shrink-0" style={{ color: l.hue }} aria-hidden />
                <span className="min-w-0">
                  <span className="block font-code text-[13px] text-ink">{it.type}</span>
                  {it.summary && <span className="block text-2xs text-ink-2 truncate">{it.summary}</span>}
                </span>
              </button>
            </li>
          )
        })}
        {!items.length && <li className="px-3 py-3 text-sm text-ink-2">Nothing in RAVEN fits this connection{q ? ` matching "${q}"` : ''}.</li>}
      </ul>
    </motion.div>
  )
}

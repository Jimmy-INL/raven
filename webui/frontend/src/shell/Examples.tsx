// RAVEN's user-guide decks, grouped by guide chapter. Opening one keeps its folder so models and
// files it references resolve when it is validated or run.
import { useEffect, useMemo, useState } from 'react'
import { motion } from 'motion/react'
import { Search, X } from 'lucide-react'
import { api, type Example } from '../lib/api'
import { useDeck } from '../lib/store'
import { parseXML } from '../lib/deck'
import { look } from '../lib/blocks'

export default function Examples({ onClose }: { onClose: () => void }) {
  const [list, setList] = useState<Example[] | null>(null)
  const [q, setQ] = useState('')
  const setDeck = useDeck(s => s.setDeck)
  useEffect(() => { api.examples().then(setList).catch(() => setList([])) }, [])
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  const sections = useMemo(() => {
    const m = new Map<string, Example[]>()
    for (const e of list ?? []) {
      if (q && !`${e.title} ${e.section} ${e.description}`.toLowerCase().includes(q.toLowerCase())) continue
      m.set(e.section, [...(m.get(e.section) ?? []), e])
    }
    return [...m]
  }, [list, q])
  const open = async (e: Example) => {
    const d = await api.example(e.id)
    setDeck(parseXML(d.xml), { name: d.name, dir: d.dir })
    onClose()
  }
  return (
    <motion.div className="fixed inset-0 z-[60] grid place-items-center bg-[color-mix(in_srgb,var(--ink)_28%,transparent)] p-6"
      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
      <motion.div role="dialog" aria-label="Guide examples" className="w-full max-w-3xl max-h-[80vh] flex flex-col rounded-l border border-line bg-panel shadow-lift overflow-hidden"
        initial={{ y: 12, scale: 0.98 }} animate={{ y: 0, scale: 1 }} exit={{ y: 6, scale: 0.99 }} transition={{ type: 'spring', stiffness: 520, damping: 38 }}
        onClick={e => e.stopPropagation()}>
        <div className="flex items-center gap-3 px-5 pt-4 pb-3 border-b border-line">
          <div className="flex-1">
            <h2 className="text-md font-semibold text-ink" style={{ fontStretch: '90%' }}>Open a guide example</h2>
            <p className="text-xs text-ink-2">The decks from RAVEN's user guide. Each opens with its folder, so it validates and runs as-is.</p>
          </div>
          <label className="relative w-56">
            <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-ink-3" aria-hidden />
            <input autoFocus className="field pl-8" placeholder="Filter" value={q} onChange={e => setQ(e.target.value)} aria-label="Filter examples" />
          </label>
          <button className="icon-btn" onClick={onClose} aria-label="Close"><X size={16} /></button>
        </div>
        <div className="flex-1 min-h-0 overflow-auto px-5 py-4 space-y-5">
          {!list && <p className="text-sm text-ink-2">Loading…</p>}
          {sections.map(([section, items]) => (
            <section key={section}>
              <h3 className="text-xs font-semibold text-ink-2 mb-2">{section}</h3>
              <div className="grid grid-cols-2 gap-2">
                {items.map(e => (
                  <button key={e.id} className="group text-left rounded-m border border-line p-3 hover:border-cher hover:shadow-2 transition-[border-color,box-shadow] duration-150 cursor-pointer" onClick={() => open(e)}>
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-sm font-medium text-ink group-hover:text-cher">{e.title}</span>
                      <span className="text-2xs text-ink-3 tabular-nums">{e.entities} entities</span>
                    </div>
                    <p className="mt-0.5 text-xs text-ink-2 line-clamp-2">{e.description}</p>
                    <div className="mt-2 flex gap-1">
                      {e.blocks.filter(b => b !== 'VariableGroups').map(b => <span key={b} className="w-4 h-1 rounded-full" style={{ background: look(b).hue }} title={b} />)}
                    </div>
                  </button>
                ))}
              </div>
            </section>
          ))}
        </div>
      </motion.div>
    </motion.div>
  )
}

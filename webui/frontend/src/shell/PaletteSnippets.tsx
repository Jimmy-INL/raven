// Real-deck examples under a palette card: "N examples" on the card (on hover or focus, always in search
// results) unfolds the list of blocks cut from RAVEN's decks for that type; one opens a preview of its
// XML beside the palette, with Insert (the block alone) and Insert with what it uses. The list starts
// closed, like every folder in the palette.
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { AnimatePresence, motion } from 'motion/react'
import { BookOpen, ChevronRight, Plus, X } from 'lucide-react'
import type { Snippet } from '../lib/api'
import { look } from '../lib/blocks'
import { insertSnippetIntoDeck, snippetKey, useSnippets } from '../lib/snippets'
import { markLines } from '../canvas/XmlPreview'
import { makeNode } from '../lib/deck'

interface Kind { block: string; type: string; subType?: string }

// the "N examples" toggle on a card; renders nothing when RAVEN's decks hold no block of this type
export function SnippetToggle({ kind, open, onToggle, searching }: { kind: Kind; open: boolean; onToggle: () => void; searching: boolean }) {
  const n = useSnippets(s => s.counts?.[snippetKey(kind.block, kind.type, kind.subType)] ?? 0)
  if (!n) return null
  const label = kind.subType ?? kind.type
  return (
    <button
      className={`absolute right-1.5 top-1 chip h-[18px] bg-panel border border-line text-ink-2 hover:text-ink hover:border-line-2 cursor-pointer transition-opacity duration-150
        ${open || searching ? 'opacity-100' : 'opacity-0 group-hover/card:opacity-100 group-focus-within/card:opacity-100 focus-visible:opacity-100'}`}
      aria-expanded={open} aria-label={`Examples of ${label} from RAVEN's decks (${n})`}
      title={`Filled-in ${label} blocks from RAVEN's user-guide and test decks`}
      onPointerDown={e => e.stopPropagation()}
      onClick={e => { e.stopPropagation(); onToggle() }}>
      <BookOpen size={10} aria-hidden />{n}
      <ChevronRight size={10} className="transition-transform duration-150" style={{ transform: open ? 'rotate(90deg)' : undefined }} aria-hidden />
    </button>
  )
}

const deckName = (path: string) => path.split('/').pop() ?? path

// the list under a card, once its toggle is open
export function SnippetList({ kind }: { kind: Kind }) {
  const key = snippetKey(kind.block, kind.type, kind.subType)
  const list = useSnippets(s => s.lists[key])
  const loadList = useSnippets(s => s.loadList)
  const [shown, setShown] = useState<{ snippet: Snippet; at: DOMRect } | null>(null)
  useEffect(() => { loadList(kind.block, kind.type, kind.subType) }, [kind.block, kind.type, kind.subType, loadList])
  return (
    <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
      transition={{ duration: 0.16, ease: [0.2, 0.8, 0.2, 1] }} className="overflow-hidden">
      <div className="ml-3.5 mr-1 mb-1.5 pl-2 border-l border-line" role="group" aria-label={`Examples of ${kind.subType ?? kind.type}`}>
        <p className="text-2xs text-ink-3 pt-0.5 pb-1">From RAVEN's decks</p>
        {list === 'loading' || list === undefined ? <p className="text-2xs text-ink-3 pb-1">Loading…</p>
          : list === 'error' ? <p className="text-2xs text-bad pb-1">Could not load the examples.</p>
          : (
            <ul>
              {list.map(sn => (
                <li key={sn.id}>
                  <button className={`w-full text-left px-1.5 py-1 rounded-s hover:bg-sunk focus-visible:bg-sunk cursor-pointer ${shown?.snippet.id === sn.id ? 'bg-sunk' : ''}`}
                    aria-haspopup="dialog" aria-expanded={shown?.snippet.id === sn.id}
                    onClick={e => { const at = e.currentTarget.getBoundingClientRect(); setShown(s => (s?.snippet.id === sn.id ? null : { snippet: sn, at })) }}>
                    <span className="text-2xs text-ink line-clamp-2 leading-[15px]" title={sn.description}>{sn.description}</span>
                    <span className="flex items-center gap-1 text-[10.5px] text-ink-3 font-code truncate">
                      {sn.label === 'guide' && <span className="chip h-4 px-1 bg-cher-soft text-cher font-sans">guide</span>}
                      <span className="truncate" title={sn.deck}>{deckName(sn.deck)}</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
      </div>
      {shown && <SnippetPreview snippet={shown.snippet} at={shown.at} onClose={() => setShown(null)} />}
    </motion.div>
  )
}

// the preview beside the palette: what Insert adds, where it comes from, what it names
function SnippetPreview({ snippet, at, onClose }: { snippet: Snippet; at: DOMRect; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const [top, setTop] = useState(at.top)
  const l = look(snippet.block)
  const lines = useMemo(() => markLines(snippet.xml, makeNode(snippet.type), []), [snippet])
  const uses = snippet.uses ?? []
  useLayoutEffect(() => {
    const h = ref.current?.offsetHeight ?? 0
    setTop(Math.max(8, Math.min(at.top - 8, window.innerHeight - h - 8)))
  }, [at.top, snippet])
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    const down = (e: PointerEvent) => {
      const t = e.target as Element | null
      if (!ref.current?.contains(t) && !t?.closest('[aria-haspopup="dialog"]')) onClose()
    }
    window.addEventListener('keydown', key, true)
    window.addEventListener('pointerdown', down, true)
    return () => { window.removeEventListener('keydown', key, true); window.removeEventListener('pointerdown', down, true) }
  }, [onClose])
  const insert = (withUses: boolean) => { insertSnippetIntoDeck(snippet, withUses); onClose() }
  const palette = document.querySelector('aside[aria-label="Entity palette"]')?.getBoundingClientRect()
  const left = (palette?.right ?? at.right) + 8
  return createPortal(
    <AnimatePresence>
      <motion.div ref={ref} role="dialog" aria-label={`Example ${snippet.type} from ${deckName(snippet.deck)}`}
        className="fixed z-[60] w-[440px] max-w-[calc(100vw-24px)] max-h-[70vh] flex flex-col rounded-l border border-line bg-panel shadow-lift overflow-hidden"
        style={{ left, top }}
        initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ type: 'spring', stiffness: 520, damping: 40 }}>
        <header className="flex items-start gap-2 px-3 pt-2.5 pb-2 border-b border-line shrink-0">
          <span className="mt-1 w-1.5 h-4 rounded-full shrink-0" style={{ background: l.hue }} aria-hidden />
          <div className="min-w-0 flex-1">
            <p className="text-xs text-ink leading-[17px]">{snippet.description}</p>
            <p className="text-[10.5px] text-ink-3 font-code truncate mt-0.5" title={snippet.deck}>{snippet.deck}</p>
          </div>
          <button className="icon-btn w-7 h-7 shrink-0" onClick={onClose} aria-label="Close example"><X size={14} /></button>
        </header>
        {snippet.refs.length > 0 && (
          <div className="px-3 py-1.5 border-b border-line shrink-0">
            <span className="text-2xs text-ink-3 mr-1">Names</span>
            {snippet.refs.slice(0, 10).map((r, k) => (
              <span key={k} className="chip bg-sunk text-ink-2 font-code text-[11px] mr-1 mb-0.5" title={`${r.role}: ${r.block} / ${r.type}`}>
                <span className="w-1.5 h-1.5 rounded-full" style={{ background: look(r.block).hue }} aria-hidden />{r.name}
              </span>
            ))}
            {snippet.refs.length > 10 && <span className="text-2xs text-ink-3">+{snippet.refs.length - 10}</span>}
          </div>
        )}
        <pre className="flex-1 min-h-0 overflow-auto px-3 py-2.5 text-[12px] leading-[19px] font-code text-ink bg-panel-2" tabIndex={0} aria-label="XML">
          {lines.map((ln, i) => <div key={i}>{ln.map((seg, k) => <span key={k} className={seg.cls}>{seg.text}</span>)}</div>)}
        </pre>
        <footer className="flex items-center gap-2 px-3 py-2 border-t border-line shrink-0">
          <button className="btn-primary h-7 text-xs" onClick={() => insert(false)} autoFocus
            title="Add this block as written, under a free name; names the deck lacks show as references to create">
            <Plus size={13} aria-hidden />Insert
          </button>
          {uses.length > 0 && (
            <button className="btn-line h-7 text-xs" onClick={() => insert(true)}
              title={`Also add from the same deck: ${uses.map(u => `${u.name} (${u.type})`).join(', ')}`}>
              Insert with what it uses ({uses.length})
            </button>
          )}
          <span className="ml-auto text-2xs text-ink-3">Cmd Z undoes</span>
        </footer>
      </motion.div>
    </AnimatePresence>,
    document.body,
  )
}

// Live XML of the block just added (or the selected one): what RAVEN will read, where it sits in
// the deck, and the places still to fill. Opens by itself after a drop; can be pinned open, in
// which case it follows the selection. Text comes from the deck's own serializer (toXML), so it is
// exactly what Save writes, and it updates as fields are edited in the inspector.
import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Code2, Pin, PinOff, Trash2, X } from 'lucide-react'
import { useDeck } from '../lib/store'
import { discardableId, discardJustAdded } from '../lib/discard'
import { useSpecs, specKey } from '../lib/specs'
import { toXML } from '../lib/deck'
import { blanksOf, type Blank } from '../lib/blanks'
import { look } from '../lib/blocks'
import type { DeckNode, NodeSpec } from '../lib/types'

// the node with this id, and its ancestors (outermost first)
function locate(root: DeckNode, id: string, trail: DeckNode[] = []): DeckNode[] | null {
  if (root.id === id) return [...trail, root]
  for (const c of root.children) {
    const hit = locate(c, id, [...trail, root])
    if (hit) return hit
  }
  return null
}

const SECTIONS = ['RunInfo', 'TestInfo', 'VariableGroups']

// the spec of a node: an entity (block child) from the entity specs, a section from the section specs
function specOf(path: DeckNode[], specs: Record<string, NodeSpec | null>, sections: Record<string, NodeSpec>): NodeSpec | undefined {
  const block = path[1]
  const node = path[path.length - 1]
  if (!block) return undefined
  if (SECTIONS.includes(block.tag)) {
    const s = sections[block.tag]
    return node === block ? s : s?.children.find(c => c.name === node.tag)
  }
  const entity = path[2]
  if (!entity || entity !== node) return undefined
  return specs[specKey(block.tag, entity.tag, entity.attrs.subType || undefined)] ?? specs[specKey(block.tag, entity.tag)] ?? undefined
}

export default function XmlPreview() {
  const deck = useDeck(s => s.deck)
  const selected = useDeck(s => s.selected)
  const added = useDeck(s => s.added)
  const select = useDeck(s => s.select)
  const specs = useSpecs(s => s.specs)
  const sections = useSpecs(s => s.sections)
  const [open, setOpen] = useState(false)
  const [pinned, setPinned] = useState(() => { try { return localStorage.getItem('studio.xmlPreview') === 'pinned' } catch { return false } })
  const [shownId, setShownId] = useState<string | null>(null)

  // a drop opens it on the new block; when pinned it follows the selection
  useEffect(() => { if (added) { setShownId(added.id); setOpen(true) } }, [added?.at])  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (pinned && selected) { setShownId(selected); setOpen(true) } }, [pinned, selected])
  const togglePin = () => {
    const next = !pinned
    setPinned(next)
    try { localStorage.setItem('studio.xmlPreview', next ? 'pinned' : '') } catch { /* private mode */ }
  }

  const path = useMemo(() => (shownId ? locate(deck, shownId) : null), [deck, shownId])
  const node = path?.[path.length - 1]
  const spec = path ? specOf(path, specs, sections) : undefined
  const blanks = useMemo(() => (node ? blanksOf(node, spec) : []), [node, spec])
  const xml = useMemo(() => (node ? toXML(node) : ''), [node])
  const lines = useMemo(() => markLines(xml, node, blanks), [xml, node, blanks])
  const where = path ? path.slice(0, -1).map(n => n.tag) : []
  const blockTag = path?.[1]?.tag ?? ''
  const l = look(blockTag)
  const isNew = !!added && added.id === shownId
  const canDiscard = useDeck(s => !!shownId && discardableId(s) === shownId)

  return (
    <>
      <AnimatePresence>
        {open && node && (
          <motion.section key="xml-preview" aria-label="XML of the selected block"
            className="absolute right-3 bottom-3 z-20 w-[460px] max-w-[calc(100%-24px)] max-h-[58%] flex flex-col rounded-l border border-line bg-panel shadow-lift overflow-hidden"
            initial={{ opacity: 0, y: 16, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: 12, transition: { duration: 0.12 } }}
            transition={{ type: 'spring', stiffness: 520, damping: 40 }}>
            <header className="flex items-center gap-2 px-3 h-10 border-b border-line shrink-0">
              <span className="w-1.5 h-4 rounded-full" style={{ background: l.hue }} aria-hidden />
              <span className="text-xs font-semibold text-ink">{isNew ? 'Added' : 'XML'}</span>
              <span className="font-code text-[12px] text-ink-2 truncate" title={[...where, node.tag].join(' > ')}>
                {[...where.slice(1), `${node.tag}${node.attrs.name ? ` "${node.attrs.name}"` : ''}`].join(' › ')}
              </span>
              <span className="ml-auto flex items-center gap-0.5">
                {canDiscard && (
                  <button className="btn-quiet h-7 px-2 text-xs text-ink-2 hover:text-bad" onClick={() => { discardJustAdded(); setOpen(false) }}
                    title="Added by mistake? Remove it (Cmd Z brings it back)">
                    <Trash2 size={13} aria-hidden />Remove
                  </button>
                )}
                <button className="icon-btn" onClick={togglePin} aria-pressed={pinned}
                  title={pinned ? 'Unpin: open only after adding a block' : 'Pin open: follow the selection'}>
                  {pinned ? <PinOff size={14} /> : <Pin size={14} />}
                </button>
                <button className="icon-btn" onClick={() => setOpen(false)} aria-label="Close XML preview"><X size={14} /></button>
              </span>
            </header>
            {blanks.length > 0 ? (
              <div className="px-3 py-2 border-b border-line bg-warn-soft shrink-0">
                <p className="text-xs text-ink mb-1.5"><b className="font-semibold">{blanks.length} to fill</b> <span className="text-ink-2">(click to edit it in the inspector)</span></p>
                <ul className="flex flex-wrap gap-1.5">
                  {blanks.slice(0, 14).map((b, k) => (
                    <li key={k}>
                      <button className="chip bg-panel border border-warn/40 text-ink font-code text-[11px] hover:border-warn cursor-pointer"
                        onClick={() => { select(path?.[2]?.id ?? path?.[1]?.id ?? b.nodeId); focusField(b) }}>{b.path}</button>
                    </li>
                  ))}
                  {blanks.length > 14 && <li className="text-2xs text-ink-3 self-center">+{blanks.length - 14} more</li>}
                </ul>
              </div>
            ) : (
              <p className="px-3 py-2 border-b border-line text-xs text-ok shrink-0">Nothing left to fill.</p>
            )}
            <pre className="flex-1 min-h-0 overflow-auto px-3 py-2.5 text-[12px] leading-[19px] font-code text-ink bg-panel-2" tabIndex={0}>
              {where.length > 1 && <span className="text-ink-3">{`<${where[1]}>  …\n`}</span>}
              {lines.map((ln, i) => (
                <div key={i} className={isNew ? 'xml-new' : undefined}>
                  {ln.map((seg, k) => seg.blank
                    ? <span key={k} className="xml-blank" title={`Fill ${seg.blank}`}>{seg.text || '…'}</span>
                    : <span key={k} className={seg.cls}>{seg.text}</span>)}
                </div>
              ))}
              {where.length > 1 && <span className="text-ink-3">{`…  </${where[1]}>`}</span>}
            </pre>
          </motion.section>
        )}
      </AnimatePresence>
      {!open && (
        <button className="absolute right-3 bottom-3 z-10 btn-line h-8 text-xs shadow-2" onClick={() => { setShownId(selected ?? added?.id ?? null); setOpen(true) }}
          disabled={!selected && !added} title="Show the XML of the selected block">
          <Code2 size={14} aria-hidden />XML
        </button>
      )}
    </>
  )
}

// put the inspector's cursor on the field a blank refers to (by its label)
function focusField(b: Blank) {
  requestAnimationFrame(() => {
    const el = document.querySelector<HTMLElement>(`aside[aria-label="Inspector"] [aria-label="${CSS.escape(b.name)}"]`)
      ?? document.querySelector<HTMLElement>(`aside[aria-label="Inspector"] [aria-label="Add ${CSS.escape(b.name)}"]`)
    el?.scrollIntoView({ block: 'center', behavior: 'smooth' })
    el?.focus()
  })
}

interface Seg { text: string; cls?: string; blank?: string }

// syntax colours, and the blank spots (empty attribute values, empty elements) marked
export function markLines(xml: string, node: DeckNode | undefined, blanks: Blank[]): Seg[][] {
  if (!node) return []
  const emptyTags = new Set(blanks.filter(b => b.kind === 'text').map(b => b.name))
  const emptyAttrs = new Set(blanks.filter(b => b.kind === 'attribute').map(b => b.name))
  return xml.split('\n').map(line => {
    const segs: Seg[] = []
    const re = /(<\/?)([\w:.-]+)|([\w:.-]+)(=)("[^"]*")|(\/?>)|([^<>]+)/g
    let m: RegExpExecArray | null
    let lastTag = ''
    while ((m = re.exec(line))) {
      if (m[2]) { segs.push({ text: m[1], cls: 'xml-punct' }, { text: m[2], cls: 'xml-tag' }); lastTag = m[2] }
      else if (m[3]) {
        segs.push({ text: ` ${m[3].trimStart()}`.replace(/^ /, ''), cls: 'xml-attr' }, { text: '=', cls: 'xml-punct' })
        if (m[5] === '""' && emptyAttrs.has(m[3].trim())) segs.push({ text: '""', blank: `@${m[3].trim()}` })
        else segs.push({ text: m[5], cls: 'xml-value' })
      } else if (m[6]) {
        // <Tag/> or <Tag></Tag> with nothing in it: the place to type the value
        if (m[6] === '/>' && emptyTags.has(lastTag)) {
          // shown as <Tag>[ ]</Tag>: the value goes between the tags (Save still writes the same XML)
          segs.push({ text: '>', cls: 'xml-punct' }, { text: '', blank: lastTag }, { text: '</', cls: 'xml-punct' }, { text: lastTag, cls: 'xml-tag' }, { text: '>', cls: 'xml-punct' })
        }
        else segs.push({ text: m[6], cls: 'xml-punct' })
      } else if (m[7]) segs.push({ text: m[7], cls: m[7].trim() ? 'xml-text' : undefined })
    }
    return segs
  })
}

// The deck as an outline, block by block, like the XML but readable. Selecting an entry opens it in
// the inspector (same form as the canvas). Drag entries to reorder steps in the run sequence.
import { useMemo } from 'react'
import { Reorder } from 'motion/react'
import { ChevronRight, GripVertical } from 'lucide-react'
import { useDeck } from '../lib/store'
import { useGraph } from '../lib/useGraph'
import { look, PALETTE_ORDER } from '../lib/blocks'
import { sequenceOf, setSequence, type Entity } from '../lib/graph'
import { summarize } from '../canvas/summary'

export default function OutlineMode() {
  const graph = useGraph()
  const deck = useDeck(s => s.deck)
  const commit = useDeck(s => s.commit)
  const sequence = useMemo(() => sequenceOf(deck), [deck])
  const groups = useMemo(() => {
    const out: { block: string; items: Entity[] }[] = []
    for (const b of ['Steps', ...PALETTE_ORDER.filter(x => x !== 'Steps')]) {
      const items = graph.entities.filter(e => e.block === b)
      if (items.length) out.push({ block: b, items })
    }
    return out
  }, [graph.entities])
  return (
    <div className="h-full overflow-auto">
      <div className="max-w-3xl mx-auto px-6 py-6 space-y-6">
        <section>
          <h2 className="panel-title mb-1">Run sequence</h2>
          <p className="text-xs text-ink-2 mb-2">Steps run top to bottom. Drag to reorder.</p>
          <Reorder.Group axis="y" values={sequence} onReorder={names => commit(setSequence(deck, names))} className="space-y-1">
            {sequence.map((name, i) => {
              const e = graph.entities.find(x => x.block === 'Steps' && x.name === name)
              return (
                <Reorder.Item key={name} value={name} className="flex items-center gap-2 h-10 px-2 rounded-m border border-line bg-panel shadow-1 cursor-grab active:cursor-grabbing"
                  whileDrag={{ scale: 1.02, boxShadow: 'var(--shadow-lift)' }}>
                  <GripVertical size={14} className="text-ink-3" aria-hidden />
                  <span className="chip bg-sunk text-ink-2 font-code">{i + 1}</span>
                  <span className="font-code text-[13px] text-ink">{name}</span>
                  <span className="text-2xs text-ink-2">{e?.type ?? <span className="text-bad">no step with this name</span>}</span>
                </Reorder.Item>
              )
            })}
          </Reorder.Group>
        </section>
        {groups.map(g => <Group key={g.block} block={g.block} items={g.items} />)}
      </div>
    </div>
  )
}

function Group({ block, items }: { block: string; items: Entity[] }) {
  const graph = useGraph()
  const select = useDeck(s => s.select)
  const selected = useDeck(s => s.selected)
  const l = look(block)
  const Icon = l.icon
  return (
    <section>
      <h2 className="flex items-center gap-2 panel-title mb-2"><Icon size={15} style={{ color: l.hue }} aria-hidden />{block}<span className="text-2xs text-ink-3 font-normal">{items.length}</span></h2>
      <ul className="rounded-m border border-line bg-panel divide-y divide-line overflow-hidden">
        {items.map(e => {
          const issues = graph.issuesOf(e.id)
          return (
            <li key={e.id}>
              <button className={`w-full flex items-center gap-3 px-3 py-2 text-left cursor-pointer ${selected === e.id ? 'bg-cher-soft' : 'hover:bg-sunk'}`} onClick={() => select(e.id)}>
                <span className="w-[3px] self-stretch rounded-full" style={{ background: l.hue }} />
                <span className="min-w-0 flex-1">
                  <span className="flex items-baseline gap-2">
                    <span className="font-code text-[13px] text-ink">{e.name}</span>
                    <span className="text-2xs text-ink-2">{e.type}{e.subType ? ` / ${e.subType}` : ''}</span>
                  </span>
                  <span className="block font-code text-[11px] text-ink-3 truncate">{(graph.nodes.get(e.id) ? summarize(e, graph.nodes.get(e.id)!) : '')}</span>
                </span>
                {issues.length > 0 && <span className={`chip ${issues.some(i => i.kind === 'error' || i.kind === 'dangling') ? 'bg-bad-soft text-bad' : 'bg-warn-soft text-warn'}`}>{issues.length}</span>}
                <ChevronRight size={14} className="text-ink-3" aria-hidden />
              </button>
            </li>
          )
        })}
      </ul>
    </section>
  )
}

// "Finish as a workflow": when a deck the user is building has the shape of a workflow template, offer
// the template's form, pre-filled. One source of truth: the same templates the gallery builds from.
import { useEffect, useState } from 'react'
import { Wand2 } from 'lucide-react'
import { useDeck } from '../lib/store'
import { useGraph } from '../lib/useGraph'
import type { CompanionTemplateMatch } from '../lib/api'
import { kindLabel, kindSetKey, templateOffers } from '../lib/companions'
import { editedSinceOpen, fetchTemplateMatches, useCompanionUi } from '../lib/companionActions'

const DEBOUNCE = 400

export default function FinishWorkflow() {
  const deck = useDeck(s => s.deck)
  const graph = useGraph()
  const edited = editedSinceOpen(deck)
  const key = kindSetKey(graph.entities)
  const [got, setGot] = useState<{ key: string; offers: CompanionTemplateMatch[] } | null>(null)
  useEffect(() => {
    // a deck just opened (a template, an example, a file) is shown as it is
    if (!edited || !graph.entities.length) return
    let live = true
    const t = setTimeout(() => {
      fetchTemplateMatches(graph.entities).then(m => { if (live) setGot({ key, offers: templateOffers(m) }) }).catch(() => {})
    }, DEBOUNCE)
    return () => { live = false; clearTimeout(t) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, edited])
  const offers = edited && got?.key === key ? got.offers : []
  if (!offers.length) return null
  const [best, ...close] = offers
  const open = (m: CompanionTemplateMatch) => {
    useCompanionUi.getState().setWorkflowStart({ id: m.id, prefill: m.prefill })
    useDeck.getState().setWorkflowsOpen(true)
  }
  return (
    <section className="mx-4 mt-3 rounded-m border border-line bg-panel-2 px-3 py-2.5" aria-label="Finish as a workflow">
      <p className="flex items-start gap-2 text-xs text-ink">
        <Wand2 size={14} className="mt-px shrink-0 text-cher" aria-hidden />
        <span>
          This deck looks like the start of the <b className="font-semibold">{best.title}</b> workflow
          <span className="text-ink-2"> ({best.matched} of its {best.total} parts).</span>
        </span>
      </p>
      {best.missing.length > 0 && (
        <p className="mt-1 pl-[22px] text-2xs text-ink-2">
          Still missing: {best.missing.slice(0, 5).map(k => kindLabel(k)).join(', ')}{best.missing.length > 5 ? `, +${best.missing.length - 5} more` : ''}
        </p>
      )}
      <div className="mt-2 pl-[22px]">
        <button className="btn-line h-7 px-2 text-xs" onClick={() => open(best)}>Finish it with the form</button>
        <p className="mt-1 text-2xs text-ink-3">The form builds a complete deck that replaces this one. Undo brings this one back.</p>
        {close.length > 0 && (
          <p className="mt-1 text-2xs text-ink-2">
            Also close:{' '}
            {close.map((m, i) => (
              <span key={m.id}>
                {i > 0 && ', '}
                <button className="text-cher hover:underline cursor-pointer" onClick={() => open(m)}>{m.title}</button>
                <span className="text-ink-3"> ({m.matched} of {m.total})</span>
              </span>
            ))}
          </p>
        )}
      </div>
    </section>
  )
}

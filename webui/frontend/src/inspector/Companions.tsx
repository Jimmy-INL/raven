// "Goes with it": what usually sits next to the selected entity in RAVEN's own decks, with the measured
// share, and an Add that creates it already wired. Fetched lazily for the selected entity only.
import { useEffect, useMemo, useState } from 'react'
import { ChevronDown, Plus } from 'lucide-react'
import { useGraph } from '../lib/useGraph'
import { look } from '../lib/blocks'
import type { CompanionKind, CompanionSuggestion } from '../lib/api'
import type { Entity } from '../lib/graph'
import { companionOptions, kindLabel, percent, phrase, shareText, splitSuggestions, suggestionKey, viaPhrase } from '../lib/companions'
import { addCompanions, fetchCompanions, useCompanionUi } from '../lib/companionActions'

const SHOWN = 6
const DEBOUNCE = 250

// suggestions for an entity in this deck, debounced and cached; null while loading or unavailable
export function useCompanions(entity: Entity | undefined): CompanionSuggestion[] | null {
  const graph = useGraph()
  const key = entity ? suggestionKey(entity, graph.entities) : ''
  const [got, setGot] = useState<{ key: string; list: CompanionSuggestion[] } | null>(null)
  useEffect(() => {
    if (!entity) return
    let live = true
    const t = setTimeout(() => {
      fetchCompanions(entity, graph.entities).then(list => { if (live) setGot({ key, list }) }).catch(() => { if (live) setGot({ key, list: [] }) })
    }, DEBOUNCE)
    return () => { live = false; clearTimeout(t) }
    // the key covers the entity kind and the deck's kind set
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return got && got.key === key ? got.list : null
}

export default function Companions({ entity }: { entity: Entity }) {
  const list = useCompanions(entity)
  const [extrasOpen, setExtrasOpen] = useState(false)
  const hints = useCompanionUi(s => s.hints)
  const setHints = useCompanionUi(s => s.setHints)
  const { main, extras } = useMemo(() => splitSuggestions(list ?? []), [list])
  if (list && !list.length) return null
  const shown = main.slice(0, SHOWN)
  return (
    <section id="companions" className="px-4 pt-3 pb-1" aria-label="Goes with it">
      <div className="flex items-baseline gap-2 mb-1.5">
        <h3 className="text-xs font-semibold text-ink">Goes with it</h3>
        <span className="text-2xs text-ink-3" title="Counted in RAVEN's test and user-guide decks, and its workflow templates">from RAVEN's own decks</span>
      </div>
      {!list ? (
        <p className="text-2xs text-ink-3 py-1">Looking up what usually goes with {entity.type}…</p>
      ) : (
        <>
          {shown.length > 0 && (
            <ul className="rounded-m border border-line divide-y divide-line">
              {shown.map(s => <Suggestion key={`${s.relation}/${s.block}/${s.type}/${s.subType ?? ''}`} s={s} anchor={entity} />)}
            </ul>
          )}
          {extras.length > 0 && (
            <>
              <button className="mt-1.5 inline-flex items-center gap-1 text-2xs font-medium text-ink-2 hover:text-ink cursor-pointer"
                onClick={() => setExtrasOpen(!extrasOpen)} aria-expanded={extrasOpen}>
                <ChevronDown size={12} className={`transition-transform duration-150 ${extrasOpen ? '' : '-rotate-90'}`} aria-hidden />
                {extrasOpen ? 'Hide' : 'Show'} common extras ({extras.length})
              </button>
              {extrasOpen && (
                <>
                  <p className="mt-1 mb-1 text-2xs text-ink-3">In most RAVEN decks, with or without {entity.type}.</p>
                  <ul className="rounded-m border border-line divide-y divide-line">
                    {extras.map(s => <Suggestion key={`${s.relation}/${s.block}/${s.type}/${s.subType ?? ''}`} s={s} anchor={entity} />)}
                  </ul>
                </>
              )}
            </>
          )}
        </>
      )}
      <label className="mt-1.5 flex items-center gap-1.5 text-2xs text-ink-2 cursor-pointer select-none">
        <input type="checkbox" className="accent-[var(--cherenkov)]" checked={hints} onChange={e => setHints(e.target.checked)} />
        Suggest these on the canvas after adding a block
      </label>
    </section>
  )
}

const kindId = (k: { block: string; type: string; subType?: string | null }) => `${k.block}/${k.type}/${k.subType ?? ''}`

function Suggestion({ s, anchor }: { s: CompanionSuggestion; anchor: Entity }) {
  const options: (CompanionKind & { share: number })[] = companionOptions(s)
  const [pick, setPick] = useState(kindId(options[0]))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [examplesOpen, setExamplesOpen] = useState(false)
  const kind = options.find(o => kindId(o) === pick) ?? options[0]
  const text = phrase(s, kind)
  const label = kindLabel(kind)
  const via = viaPhrase(s)
  const add = async () => {
    setBusy(true); setError(null)
    try {
      await addCompanions(anchor.id, [{ s, kind: { block: kind.block, type: kind.type, subType: kind.subType } }])
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <li className="flex items-start gap-2 px-2.5 py-2">
      <span className="mt-[5px] w-1.5 h-1.5 rounded-full shrink-0" style={{ background: look(kind.block).hue }} aria-hidden />
      <div className="flex-1 min-w-0">
        <p className="text-xs text-ink leading-[17px]">
          <span className="font-code text-[12px]">{label}</span>{text.slice(label.length)}
        </p>
        <p className="text-2xs text-ink-2">
          {shareText(s, anchor.subType && anchor.type === 'ROM' ? `${anchor.subType} ROM` : anchor.type, kind)}
          {s.examples.length > 0 && (
            <>
              {' · '}
              <button className="text-ink-2 underline decoration-dotted underline-offset-2 hover:text-cher cursor-pointer"
                title={s.examples.join('\n')} onClick={() => setExamplesOpen(!examplesOpen)} aria-expanded={examplesOpen}>
                {s.examples.length === 1 ? 'example' : 'examples'}
              </button>
            </>
          )}
        </p>
        {via && <p className="text-2xs text-ink-3">{via}</p>}
        {examplesOpen && (
          <ul className="mt-1 space-y-0.5">
            {s.examples.map(p => <li key={p} className="font-code text-[11px] text-ink-2 break-all select-all">{p}</li>)}
          </ul>
        )}
        {options.length > 1 && (
          <label className="mt-1 flex items-center gap-1 text-2xs text-ink-2">
            as
            <select className="h-6 rounded-s border border-line bg-panel text-2xs text-ink px-1 cursor-pointer hover:border-line-2"
              value={pick} onChange={e => setPick(e.target.value)} aria-label={`Type of ${s.type} to add`}>
              {options.map(o => <option key={kindId(o)} value={kindId(o)}>{kindLabel(o)} ({percent(o.share)})</option>)}
            </select>
          </label>
        )}
        {error && <p className="text-2xs text-bad">{error}</p>}
      </div>
      <button className="shrink-0 inline-flex items-center gap-0.5 h-6 px-1.5 rounded-s border border-line bg-panel text-2xs font-medium text-ink hover:border-cher hover:text-cher cursor-pointer disabled:opacity-50"
        onClick={add} disabled={busy} aria-label={`Add ${text}`}>
        <Plus size={12} aria-hidden />Add
      </button>
    </li>
  )
}

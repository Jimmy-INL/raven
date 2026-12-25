// Companion graph, the parts that touch the deck and the server: cached suggestion fetches, adding a
// companion (one commit per click, wired the right way, placed beside its anchor), the hint setting,
// and the hand-off of a template match to the workflow gallery. Only ever run on a user action.
import { create } from 'zustand'
import { api, type CompanionKind, type CompanionSuggestion, type CompanionTemplateMatch } from './api'
import { useDeck } from './store'
import { useInteraction } from '../canvas/interaction'
import { addRef, BLOCK_RANK, entitiesOf, portsFor, refsOf, type Entity, type Ref } from './graph'
import { newEntity } from './create'
import { flowEdge } from './layout'
import { companionOptions, kindSetKey, spotNear, suggestionKey, wiringFor } from './companions'
import type { DeckNode } from './types'

// ---- fetches, cached per (anchor kind, deck kind set) ---------------------------------------------
const LIMIT = 12
const suggestionCache = new Map<string, Promise<CompanionSuggestion[]>>()
const templateCache = new Map<string, Promise<CompanionTemplateMatch[]>>()
type KindLike = { block: string; type: string; subType?: string | null }
const kinds = (entities: KindLike[]) => entities.map(e => ({ block: e.block, type: e.type, subType: e.subType ?? null }))

export function fetchCompanions(anchor: KindLike, entities: KindLike[]): Promise<CompanionSuggestion[]> {
  const key = suggestionKey(anchor, entities)
  let p = suggestionCache.get(key)
  if (!p) {
    p = api.companions(anchor.block, anchor.type, anchor.subType ?? null, kinds(entities), LIMIT)
    p.catch(() => suggestionCache.delete(key))
    suggestionCache.set(key, p)
  }
  return p
}
// every link RAVEN's decks make from an anchor kind, whatever the deck already has (for ordering the
// "Create it as:" choices of a reference the anchor holds); null when the server cannot say
const roleCache = new Map<string, Promise<CompanionSuggestion[] | null>>()
export function fetchRoleShares(anchor: KindLike): Promise<CompanionSuggestion[] | null> {
  const key = suggestionKey(anchor, [])
  let p = roleCache.get(key)
  if (!p) {
    p = api.companions(anchor.block, anchor.type, anchor.subType ?? null, [], 100).catch(() => { roleCache.delete(key); return null })
    roleCache.set(key, p)
  }
  return p
}
export function fetchTemplateMatches(entities: KindLike[]): Promise<CompanionTemplateMatch[]> {
  const key = kindSetKey(entities)
  let p = templateCache.get(key)
  if (!p) {
    p = api.companionTemplates(kinds(entities))
    p.catch(() => templateCache.delete(key))
    templateCache.set(key, p)
  }
  return p
}

// ---- small UI state: hints on/off, a workflow the gallery should open on ---------------------------
const HINT_KEY = 'studio.companionHints'
const readHints = () => { try { return localStorage.getItem(HINT_KEY) !== 'off' } catch { return true } }
interface CompanionUi {
  hints: boolean
  setHints: (on: boolean) => void
  workflowStart: { id: string; prefill: Record<string, string> } | null
  setWorkflowStart: (v: { id: string; prefill: Record<string, string> } | null) => void
}
export const useCompanionUi = create<CompanionUi>(set => ({
  hints: readHints(),
  setHints: hints => { try { localStorage.setItem(HINT_KEY, hints ? 'on' : 'off') } catch { /* private mode */ } set({ hints }) },
  workflowStart: null,
  setWorkflowStart: workflowStart => set({ workflowStart }),
}))
// the gallery reads this when it opens; it is cleared when the gallery closes (read, not taken, so a
// second mount of the same dialog, as in React's strict mode, sees it too)
export const workflowStartOf = () => useCompanionUi.getState().workflowStart
useDeck.subscribe((s, prev) => { if (prev.workflowsOpen && !s.workflowsOpen) useCompanionUi.getState().setWorkflowStart(null) })

// The deck as it was last opened (setDeck). Template decks and examples are shown as they are: the
// deck panel offers "finish as a workflow" only once the user has edited the deck since it opened.
let opened: DeckNode = useDeck.getState().deck
useDeck.subscribe((s, prev) => { if (s.loads !== prev.loads) opened = s.deck })
export const editedSinceOpen = (deck: DeckNode) => deck !== opened

// ---- adding companions ----------------------------------------------------------------------------
export interface CompanionPick { s: CompanionSuggestion; kind?: CompanionKind }

const portOf = async (e: Entity, role: string) => {
  const spec = e.block === 'Steps' ? undefined : await api.entity(e.block, e.type, e.subType).catch(() => undefined)
  return portsFor(e.block, e.type, spec).find(p => p.role === role)
}
// whether data flows out of `of` along the reference from -> to (then the other end goes to its right)
const right = (ref: Pick<Ref, 'from' | 'to' | 'role'>, of: string) => flowEdge({ id: '', targetName: '', path: '', ...ref })?.[0] === of

// Create each picked companion in turn on `deck`, wired as its relation says and placed beside its
// anchor. Direct links go first so a co-occurring type can be wired into a Step created in the same
// batch (MonteCarlo: MultiRun, then the PointSet as its Input).
export async function applyCompanions(deck: DeckNode, layout: Record<string, { x: number; y: number }>, anchorId: string, picks: CompanionPick[]) {
  const order = [...picks].sort((a, b) => Number(a.s.relation === 'cooccurs') - Number(b.s.relation === 'cooccurs'))
  let next = deck
  let at = layout
  const created: Entity[] = []
  for (const { s, kind } of order) {
    const anchor = entitiesOf(next).find(e => e.id === anchorId)
    if (!anchor) throw new Error('the entity is no longer in the deck')
    const k = kind ?? companionOptions(s)[0]
    const made = await newEntity(next, k.block, k.type, k.subType ?? undefined)
    const e: Entity = { id: made.node.id, block: k.block, type: k.type, name: made.node.attrs.name, subType: k.subType ?? undefined }
    next = made.deck
    const w = wiringFor(s)
    let beside = anchor.id
    let side = (BLOCK_RANK[k.block] ?? 9) >= (BLOCK_RANK[anchor.block] ?? 9)
    if (w.holder === 'anchor' && w.role) {
      const port = await portOf(anchor, w.role)
      if (port?.accepts.includes(k.block)) { next = addRef(next, anchor, port, e); side = right({ from: anchor.id, to: e.id, role: w.role }, anchor.id) }
    } else if (w.holder === 'new' && w.role) {
      const port = await portOf(e, w.role)
      if (port?.accepts.includes(anchor.block)) { next = addRef(next, e, port, anchor); side = right({ from: e.id, to: anchor.id, role: w.role }, anchor.id) }
    } else if (w.holder === 'step' && w.role) {
      const steps = entitiesOf(next).filter(x => x.block === 'Steps' && x.type === w.step)
      const refs = refsOf(next)
      const step = steps.find(st => refs.some(r => r.from === st.id && r.role === w.anchorRole && r.to === anchor.id))
      const port = step ? await portOf(step, w.role) : undefined
      if (step && port?.accepts.includes(k.block)) {
        next = addRef(next, step, port, e)
        beside = step.id
        side = right({ from: step.id, to: e.id, role: w.role }, step.id)
      }
    }
    const pos = spotNear(at, beside, side)
    if (pos) at = { ...at, [e.id]: pos }
    created.push(e)
  }
  return { deck: next, layout: at, created }
}

// One commit for the whole click, so one Undo removes everything it created. The selection stays on
// the anchor, so its other companions can be added next. If the deck changed while the schema loaded,
// it runs again on the new deck.
export async function addCompanions(anchorId: string, picks: CompanionPick[]): Promise<Entity[]> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const before = useDeck.getState()
    const out = await applyCompanions(before.deck, before.layout, anchorId, picks)
    const s = useDeck.getState()
    if (s.deck !== before.deck) continue
    for (const e of out.created) if (out.layout[e.id]) s.moveNode(e.id, out.layout[e.id])
    s.commit(out.deck)
    if (out.created.length) useInteraction.getState().setReveal({ anchor: anchorId, ids: out.created.map(e => e.id) })
    return out.created
  }
  return []
}

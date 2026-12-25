// Take back a block added by mistake: the block the user just added (palette double-click, Enter, a
// drop, quick add or a snippet insert) can be removed in one click until anything else in the deck
// changes. An insert that brought several blocks (Insert with what it uses) is taken back whole.
import { useDeck } from './store'
import { entitiesOf, removeEntity } from './graph'

type AddState = { added: { id: string; depth: number; ids?: string[] } | null; past: unknown[] }

// the id of the block that can still be taken back, or null once the user has edited anything since
export function discardableId(s: AddState): string | null {
  return s.added && s.past.length === s.added.depth ? s.added.id : null
}

// every entity the take-back removes: the added block and whatever came in with it
export function discardableIds(s: AddState): string[] {
  const id = discardableId(s)
  return id ? [...new Set([id, ...(s.added?.ids ?? [])])] : []
}

export function discardJustAdded(): boolean {
  const s = useDeck.getState()
  const ids = new Set(discardableIds(s))
  const gone = entitiesOf(s.deck).filter(e => ids.has(e.id))
  if (!gone.length) return false
  let next = gone.reduce((deck, e) => removeEntity(deck, e), s.deck)
  // a block the add created (it was not in the deck before) goes too once empty
  const before = s.past[s.past.length - 1]
  const had = new Set(before?.children.map(c => c.tag) ?? [])
  const blocks = new Set(gone.map(e => e.block))
  next = { ...next, children: next.children.filter(c => !(blocks.has(c.tag) && !had.has(c.tag) && !c.children.length)) }
  // one commit, so one undo brings them all back
  s.commit(next, null)
  s.setAdded(null)
  return true
}

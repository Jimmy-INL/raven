// Take back a block added by mistake: the block the user just added (palette double-click, Enter, a
// drop or quick add) can be removed in one click until anything else in the deck changes.
import { useDeck } from './store'
import { entitiesOf, removeEntity } from './graph'

type AddState = { added: { id: string; depth: number } | null; past: unknown[] }

// the id of the block that can still be taken back, or null once the user has edited anything since
export function discardableId(s: AddState): string | null {
  return s.added && s.past.length === s.added.depth ? s.added.id : null
}

export function discardJustAdded(): boolean {
  const s = useDeck.getState()
  const id = discardableId(s)
  const entity = id ? entitiesOf(s.deck).find(e => e.id === id) : undefined
  if (!entity) return false
  s.commit(removeEntity(s.deck, entity), null)
  s.setAdded(null)
  return true
}

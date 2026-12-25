// Real-deck snippets: filled-in blocks cut from RAVEN's own decks (backend/snippets.py), inserted from
// the palette. Insert adds the block as written, under a free name, in one commit; a name it references
// that the deck lacks shows as the usual dangling reference ("Create it"). Insert with what it uses also
// brings the blocks it references in its source deck, renamed where taken, with the references between
// them kept. Only ever run on a user action.
import { create } from 'zustand'
import { api, type Snippet, type SnippetBlock } from './api'
import { parseXML } from './deck'
import { entitiesOf, insertEntity, NAME_REFS, renamePipeRefs, sequenceOf, setSequence, type Entity } from './graph'
import { useDeck } from './store'
import { useInteraction } from '../canvas/interaction'
import type { DeckNode } from './types'

// the index key of a palette card: "Samplers|MonteCarlo|*", or "Models|ROM|MSR" for a subType card
export const snippetKey = (block: string, type: string, subType?: string | null) =>
  `${block}|${type}|${subType ? subType : '*'}`

interface SnippetState {
  counts: Record<string, number> | null
  lists: Record<string, Snippet[] | 'loading' | 'error'>
  loadCounts: () => void
  loadList: (block: string, type: string, subType?: string | null) => void
}

// counts and lists are fetched on first use (a click in the palette), never on deck load
export const useSnippets = create<SnippetState>((set, get) => ({
  counts: null,
  lists: {},
  loadCounts: () => {
    if (get().counts) return
    set({ counts: {} })
    api.snippetCounts().then(counts => set({ counts }), () => set({ counts: null }))
  },
  loadList: (block, type, subType) => {
    const key = snippetKey(block, type, subType)
    const have = get().lists[key]
    if (have && have !== 'error') return
    set(s => ({ lists: { ...s.lists, [key]: 'loading' } }))
    api.snippets(block, type, subType).then(
      list => set(s => ({ lists: { ...s.lists, [key]: list } })),
      () => set(s => ({ lists: { ...s.lists, [key]: 'error' } })))
  },
}))

// the name as written when free, else the first free "name2", "name3" ...
function freeName(taken: Set<string>, base: string): string {
  if (!taken.has(base)) return base
  for (let i = 2; ; i++) if (!taken.has(`${base}${i}`)) return `${base}${i}`
}

// point the references inside a block at the new names of blocks inserted with it (key "block|oldName")
function retarget(node: DeckNode, block: string, renames: Map<string, string>): DeckNode {
  const walk = (n: DeckNode): DeckNode => {
    if (!n.children.length) {
      const text = n.text.trim()
      let next: string | undefined
      if (n.attrs.class && text) next = renames.get(`${n.attrs.class}|${text}`)
      else if (NAME_REFS[n.tag] && text) next = NAME_REFS[n.tag].map(b => renames.get(`${b}|${text}`)).find(Boolean)
      else if (block === 'OutStreams') {
        const text = renamePipeRefs(n.text, name => renames.get(`DataObjects|${name}`))
        if (text !== n.text) return { ...n, text }
      }
      return next ? { ...n, text: next } : n
    }
    const children = n.children.map(walk)
    return children.every((c, i) => c === n.children[i]) ? n : { ...n, children }
  }
  return walk(node)
}

export interface Inserted { deck: DeckNode; node: DeckNode; entities: Entity[] }

// Insert a snippet (and, optionally, the blocks it uses) into the deck. Pure: the caller commits.
export function insertSnippet(deck: DeckNode, main: SnippetBlock, uses: SnippetBlock[] = []): Inserted {
  const items = [main, ...uses]
  const taken = new Set(entitiesOf(deck).map(e => e.name))
  const renames = new Map<string, string>()
  const nodes = items.map((it): DeckNode => {
    const node = parseXML(it.xml)
    const old = node.attrs.name ?? ''
    const name = freeName(taken, old || it.type.charAt(0).toLowerCase() + it.type.slice(1))
    taken.add(name)
    if (name !== old) renames.set(`${it.block}|${old}`, name)
    return { ...node, attrs: { ...node.attrs, name } }
  })
  let next = deck
  const entities: Entity[] = []
  nodes.forEach((n, i) => {
    const block = items[i].block
    const node = i === 0 && !uses.length ? n : retarget(n, block, renames)
    nodes[i] = node
    next = insertEntity(next, block, node)
    if (block === 'Steps') next = setSequence(next, [...sequenceOf(next), node.attrs.name])
    entities.push({ id: node.id, block, type: node.tag, name: node.attrs.name, subType: node.attrs.subType || undefined })
  })
  return { deck: next, node: nodes[0], entities }
}

// The palette's Insert: one commit (one undo step), the new block selected, its XML preview and the
// take-back x shown on it (taking back everything the insert added), and the canvas panned to it.
export function insertSnippetIntoDeck(snippet: Snippet, withUses = false): Inserted {
  const s = useDeck.getState()
  const out = insertSnippet(s.deck, snippet, withUses ? snippet.uses ?? [] : [])
  s.commit(out.deck, out.node.id)
  s.setAdded(out.node.id, { ids: out.entities.map(e => e.id), withUses: withUses && out.entities.length > 1 })
  useInteraction.getState().setReveal({ anchor: null, ids: out.entities.map(e => e.id) })
  return out
}

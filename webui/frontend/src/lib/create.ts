// Create a new entity from its schema: required attributes and sub-nodes pre-filled, a unique name.
import { api } from './api'
import { makeNode, scaffold } from './deck'
import { insertEntity, setSequence, sequenceOf, uniqueName } from './graph'
import type { DeckNode } from './types'

export async function newEntity(deck: DeckNode, block: string, type: string, subType?: string): Promise<{ deck: DeckNode; node: DeckNode }> {
  const spec = await api.entity(block, type, subType).catch(() => api.entity(block, type))
  const node = scaffold(spec)
  const base = (subType && subType !== 'GeneralPlot' ? subType : type).replace(/[^A-Za-z0-9]/g, '')
  node.attrs = { ...node.attrs, name: uniqueName(deck, base) }
  if (subType) node.attrs.subType = subType
  // every DataObject needs its variable lists, even though the spec marks them optional
  if (block === 'DataObjects') {
    for (const tag of ['Input', 'Output']) if (!node.children.some(c => c.tag === tag)) node.children.push(makeNode(tag))
  }
  let next = insertEntity(deck, block, node)
  if (block === 'Steps') next = setSequence(next, [...sequenceOf(next), node.attrs.name])
  return { deck: next, node }
}

// A deck section (RunInfo, TestInfo, VariableGroups). RunInfo and TestInfo exist once: a drop
// creates the section with its required settings, or returns the existing one. VariableGroups
// gets a new <Group>. Returns the node to show (the section, or the new group).
export async function newSection(deck: DeckNode, block: string): Promise<{ deck: DeckNode; node: DeckNode; created: boolean }> {
  const spec = await api.blockSpec(block)
  const existing = deck.children.find(c => c.tag === block)
  if (block === 'VariableGroups') {
    const groupSpec = spec.children.find(c => c.name === 'Group')
    const group = groupSpec ? scaffold(groupSpec) : makeNode('Group')
    const taken = new Set((existing?.children ?? []).map(g => g.attrs.name))
    let k = 1
    while (taken.has(`group${k}`)) k++
    group.attrs = { ...group.attrs, name: `group${k}` }
    const section = existing ?? makeNode('VariableGroups')
    const updated = { ...section, children: [...section.children, group] }
    const children = existing ? deck.children.map(c => (c.id === existing.id ? updated : c)) : [...deck.children, updated]
    return { deck: { ...deck, children }, node: group, created: true }
  }
  if (existing) return { deck, node: existing, created: false }
  const node = scaffold(spec)
  // RunInfo first, TestInfo right after it: where RAVEN decks put them
  const at = block === 'RunInfo' ? 0 : deck.children[0]?.tag === 'RunInfo' ? 1 : 0
  const children = [...deck.children.slice(0, at), node, ...deck.children.slice(at)]
  return { deck: { ...deck, children }, node, created: true }
}

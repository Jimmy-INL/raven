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

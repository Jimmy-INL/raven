// Create a new entity from its schema: required attributes and sub-nodes pre-filled, a unique name.
import { api } from './api'
import { findNode, makeNode, scaffold, updateNode } from './deck'
import { addRef, ENTITY_BLOCKS, entitiesOf, insertEntity, NAME_REFS, portsFor, refsOf, setSequence, sequenceOf, uniqueName,
  type Entity, type PortSpec, type Ref } from './graph'
import { flowEdge, NODE_W } from './layout'
import type { BlockSummary, DeckNode } from './types'

// name: use exactly this name (an entity a reference already names); default is a fresh unique one
export async function newEntity(deck: DeckNode, block: string, type: string, subType?: string, name?: string): Promise<{ deck: DeckNode; node: DeckNode }> {
  const spec = await api.entity(block, type, subType).catch(() => api.entity(block, type))
  const node = scaffold(spec)
  const base = (subType && subType !== 'GeneralPlot' ? subType : type).replace(/[^A-Za-z0-9]/g, '')
  node.attrs = { ...node.attrs, name: name ?? uniqueName(deck, base) }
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

// ---- create what a reference names ----------------------------------------------------------------
// A reference to a name the deck does not have (a Step's <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
// with no sampler "mc") can be fixed by creating that entity: its block from the reference's class, its
// type from the type attribute, its scaffold from the schema. Only ever run on a user action, never on load.
export interface Target { block: string; type: string }
export type TargetPlan = { target: Target } | { choices: Target[] }

// Which entity a reference asks for. When the type is not given (or not one the block has), the answer is
// the list of types to choose from, never a guess. A block with one entity type needs no choice; a file
// reference has no type in RAVEN (type=""), and a plain Input file is what it means.
export function targetOf(refNode: DeckNode, from: Entity | undefined, blocks: Record<string, BlockSummary> | null): TargetPlan {
  const cls = refNode.attrs.class ?? ''
  const type = (refNode.attrs.type ?? '').trim()
  const known = (ENTITY_BLOCKS as readonly string[]).includes(cls)
  const port = from ? portsFor(from.block, from.type).find(p => p.role === refNode.tag) : undefined
  // a plain-name reference (<distribution>, <function>) names its block by its tag
  const candidates = known ? [cls] : (port?.accepts ?? (cls ? undefined : NAME_REFS[refNode.tag]?.slice(0, 1)) ?? [])
  const typesOf = (b: string) => blocks?.[b]?.entities ?? null
  if (type) {
    // without the catalog, trust the reference; with it, the type must be one the block has
    const fits = candidates.filter(b => !blocks || !!typesOf(b)?.includes(type))
    if (fits.length === 1) return { target: { block: fits[0], type } }
  } else if (candidates.length === 1) {
    const b = candidates[0]
    const t = typesOf(b)
    if (t?.length === 1) return { target: { block: b, type: t[0] } }
    if (b === 'Files' && (!t || t.includes('Input'))) return { target: { block: b, type: 'Input' } }
  }
  return { choices: candidates.flatMap(b => (typesOf(b) ?? []).map(t => ({ block: b, type: t }))) }
}

export interface Created { deck: DeckNode; node: DeckNode; entity: Entity }

// Create the entity a dangling reference names, with exactly that name, and complete the reference's
// class/type if the user had to pick them. Returns the choices instead when the type is not determined.
export async function createReferenced(deck: DeckNode, ref: Ref, pick?: Target): Promise<Created | { choices: Target[] }> {
  const refNode = findNode(deck, ref.id)
  if (!refNode) throw new Error(`reference ${ref.id} is not in the deck`)
  const entities = entitiesOf(deck)
  const live = refsOf(deck, entities).find(r => r.id === ref.id)
  const resolved = live?.to ? entities.find(e => e.id === live.to) : undefined
  if (resolved) return { deck, node: findNode(deck, resolved.id)!, entity: resolved }
  let target = pick
  if (!target) {
    const plan = targetOf(refNode, entities.find(e => e.id === ref.from), await api.blocks().catch(() => null))
    if ('choices' in plan) return plan
    target = plan.target
  }
  const name = refNode.text.trim() || ref.targetName
  const made = await newEntity(deck, target.block, target.type, undefined, name)
  let next = made.deck
  // a file reference keeps its empty type; anything else names the type it now points at
  const oldType = (refNode.attrs.type ?? '').trim()
  const type = target.block === 'Files' && !oldType ? '' : target.type
  // a plain-name reference stays a plain name: RAVEN reads <distribution>dist1</distribution> as it is
  if (!(live ?? ref).plain && (refNode.attrs.class !== target.block || oldType !== type)) {
    next = updateNode(next, refNode.id, n => ({ ...n, attrs: { ...n.attrs, class: target!.block, type } }))
  }
  return { deck: next, node: made.node, entity: { id: made.node.id, block: target.block, type: target.type, name } }
}

// Create every dangling reference in `refs` (default: all of them) that can be created without a choice.
// Two references to the same missing name in the same block make one entity. Those that need a type
// picked come back in `skipped`.
export async function createAllReferenced(deck: DeckNode, refs?: Ref[]): Promise<{ deck: DeckNode; created: { entity: Entity; ref: Ref }[]; skipped: { ref: Ref; choices: Target[] }[] }> {
  const wanted = refs ? new Set(refs.map(r => r.id)) : null
  const todo = refsOf(deck).filter(r => !r.to && !r.implicit && !r.external && (!wanted || wanted.has(r.id)))
  let next = deck
  const created: { entity: Entity; ref: Ref }[] = []
  const skipped: { ref: Ref; choices: Target[] }[] = []
  for (const r of todo) {
    if (refsOf(next).find(x => x.id === r.id)?.to) continue
    const out = await createReferenced(next, r)
    if ('choices' in out) { skipped.push({ ref: r, choices: out.choices }); continue }
    next = out.deck
    created.push({ entity: out.entity, ref: r })
  }
  return { deck: next, created, skipped }
}

// Create an entity and wire it to `from` through `port` in one step (the quick-add and companion
// suggestions path): newEntity for the scaffold, addRef for the reference.
export async function createAndWire(deck: DeckNode, from: Entity, port: PortSpec, block: string, type: string, subType?: string, name?: string): Promise<Created> {
  const made = await newEntity(deck, block, type, subType, name)
  const entity: Entity = { id: made.node.id, block, type, name: made.node.attrs.name, subType }
  return { deck: addRef(made.deck, from, port, entity), node: made.node, entity }
}

// Where a new entity goes on the canvas: beside the entity that references it, on the side the data
// flows (what it reads to the left, what it writes to the right), in the first free slot. Null when the
// referencing entity has no position yet (the automatic layout places it then).
type Pos = { x: number; y: number }
export function spotBeside(layout: Record<string, Pos>, ref: Ref): Pos | null {
  const p = layout[ref.from]
  if (!p) return null
  const right = flowEdge({ ...ref, to: 'new' })?.[0] === ref.from
  const x = p.x + (right ? NODE_W + 110 : -(NODE_W + 110))
  const taken = (y: number) => Object.values(layout).some(q => Math.abs(q.x - x) < NODE_W && Math.abs(q.y - y) < 90)
  let y = p.y
  for (let k = 1; taken(y) && k < 40; k++) y = p.y + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 100
  return { x, y }
}

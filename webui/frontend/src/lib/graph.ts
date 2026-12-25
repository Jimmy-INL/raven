// The canvas is a live view of the deck, never a second copy of it.
//
// Nodes: every named entity in an entity block (a <MonteCarlo name="mc">, a <PointSet name="out">...).
// Edges: every reference one entity makes to another, which RAVEN writes two ways:
//   1. typed references   <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>  (Steps, Optimizers, ...)
//   2. plain-name refs    <distribution>normal</distribution>, <source>samples</source> (Samplers, OutStreams)
// Drawing a wire on the canvas writes one of those references into the deck; deleting a wire removes it.
import type { DeckNode } from './types'
import { makeNode, updateNode } from './deck'

export const ENTITY_BLOCKS = ['Steps', 'Samplers', 'Optimizers', 'Models', 'Distributions', 'DataObjects',
  'OutStreams', 'Functions', 'Metrics', 'Files', 'Databases'] as const
export type Block = (typeof ENTITY_BLOCKS)[number]

// Column each block sits in for the automatic layout (left to right = how data flows through a run).
export const BLOCK_RANK: Record<string, number> = {
  Distributions: 0, Files: 0, Functions: 0, Metrics: 0,
  Samplers: 1, Optimizers: 1,
  Models: 2, Databases: 2,
  Steps: 3,
  DataObjects: 4,
  OutStreams: 5,
}

export interface Entity {
  id: string          // DeckNode id of the entity
  block: string       // Samplers
  type: string        // MonteCarlo
  name: string        // mc
  subType?: string    // ROM subType, Plot subType ...
}

export interface Ref {
  id: string          // DeckNode id of the referencing child (e.g. the <Sampler> or <distribution>)
  from: string        // entity id that holds the reference (the Step, the Sampler ...)
  to: string | null   // entity id referenced; null when the name does not resolve (a dangling ref)
  role: string        // tag of the referencing node: Input, Output, Model, distribution, source ...
  targetName: string
  targetBlock?: string
  path: string        // where it sits in the from-entity, for labels: "variable[v0] / distribution"
  implicit?: boolean  // read from plot settings ("samples|Output|r"); shown, but edited in the plot itself
  plain?: boolean     // a plain-name reference (<distribution>dist1</distribution>): no class or type to write
  external?: string   // unresolved, but its block is loaded with <ExternalXML>: the file it may come from
}

// Plot settings name their data inline: <x>samples|Input|v0</x>
const PIPE_REF = /^\s*([A-Za-z_][\w.-]*)\|(Input|Output|input|output)\b/
// every data name in plot-settings text, with what precedes it ("ans2, outputDataMC|Output|ans2")
const PIPE_NAME = /(^|[\s,(])([A-Za-z_][\w.-]*)(?=\|(?:Input|Output|input|output)\b)/g

// Rewrite the data names in plot-settings text ("samples|Output|y" -> "samples2|Output|y"), keeping
// everything after the name. `to` gives the new name, or undefined to keep it.
export function renamePipeRefs(text: string, to: (name: string) => string | undefined): string {
  return text.replace(PIPE_NAME, (all, pre: string, name: string) => {
    const next = to(name)
    return next ? `${pre}${next}` : all
  })
}

// Blocks an <ExternalXML> may fill, with the file each loads from: a top-level
// <ExternalXML node="Samplers" xmlToLoad="shared/samplers.xml"/>, or one inside the block. Names in
// those blocks are not in this file, so a reference this file cannot resolve may be found there.
export function externalSources(deck: DeckNode): Map<string, string> {
  const out = new Map<string, string>()
  const file = (x: DeckNode) => (x.attrs.xmlToLoad ?? '').trim().split(/[\\/]/).pop() || 'an external file'
  for (const c of deck.children) {
    if (c.tag === 'ExternalXML' && c.attrs.node) {
      const block = c.attrs.node.trim()
      if (!out.has(block)) out.set(block, file(c))
    } else {
      const inner = c.children.find(k => k.tag === 'ExternalXML')
      if (inner && !out.has(c.tag)) out.set(c.tag, file(inner))
    }
  }
  return out
}

// Plain-name references RAVEN resolves by name (no class/type attributes), keyed by tag.
// Learned from the RAVEN test suite: <distribution> in Samplers/Optimizers, <source> in OutStreams, ...
export const NAME_REFS: Record<string, string[]> = {
  distribution: ['Distributions'],
  source: ['DataObjects', 'Databases', 'Models'],   // a Print of a ROM names the model
  function: ['Functions'],
  Target: ['Functions'],
  target: ['Functions'],
}

// Plain names that can only mean an entity, so a name the deck lacks is a dangling reference: the
// <distribution> and <function> of a Sampler's or Optimizer's <variable> (RAVEN reads both as the name of
// a Distributions / Functions entity). Elsewhere a plain name may be a file (<source>) or a variable
// (a ROM's <Target>), so it is only an edge when it resolves. Checked on RAVEN's 819 test decks.
export function strictNameRef(fromBlock: string, tag: string, parentTag: string): boolean {
  return (fromBlock === 'Samplers' || fromBlock === 'Optimizers') && parentTag === 'variable'
    && (tag === 'distribution' || tag === 'function')
}

export function entitiesOf(deck: DeckNode): Entity[] {
  const out: Entity[] = []
  for (const block of deck.children) {
    if (!(ENTITY_BLOCKS as readonly string[]).includes(block.tag)) continue
    for (const e of block.children) {
      // an <ExternalXML> inside a block loads entities from a file; it is not one itself
      if (e.tag === 'ExternalXML') continue
      out.push({ id: e.id, block: block.tag, type: e.tag, name: e.attrs.name ?? '', subType: e.attrs.subType || undefined })
    }
  }
  return out
}

export function refsOf(deck: DeckNode, entities = entitiesOf(deck)): Ref[] {
  const byName = new Map<string, Entity[]>()
  for (const e of entities) byName.set(e.name, [...(byName.get(e.name) ?? []), e])
  const resolve = (name: string, block?: string, type?: string) => {
    const hits = byName.get(name) ?? []
    return hits.find(h => (!block || h.block === block) && (!type || h.type === type))
      ?? hits.find(h => !block || h.block === block) ?? null
  }
  // a name this file lacks in a block an <ExternalXML> fills may be in that file: not dangling
  const external = externalSources(deck)
  const refs: Ref[] = []
  for (const from of entities) {
    const node = findById(deck, from.id)
    if (!node) continue
    const walk = (n: DeckNode, trail: string[]) => {
      for (const c of n.children) {
        const label = c.attrs.name ? `${c.tag}[${c.attrs.name}]` : c.tag
        const text = c.text.trim()
        // a reference names its block in class and its type in type; one whose type was deleted is still
        // a reference when class is a block (RAVEN's decks use class without type only outside entities)
        const isRef = !!c.attrs.class && (c.attrs.type !== undefined || (ENTITY_BLOCKS as readonly string[]).includes(c.attrs.class))
        if (isRef && text && !c.children.length) {
          const to = resolve(text, c.attrs.class, c.attrs.type)
          const ext = to ? undefined : external.get(c.attrs.class)
          refs.push({ id: c.id, from: from.id, to: to?.id ?? null, role: c.tag, targetName: text, targetBlock: c.attrs.class, path: [...trail, c.tag].join(' / '), ...(ext ? { external: ext } : {}) })
        } else if (NAME_REFS[c.tag] && text && !c.children.length) {
          const blocks = NAME_REFS[c.tag]
          const to = blocks.map(b => resolve(text, b)).find(Boolean) ?? null
          // plain names are only edges when they resolve (<source> can also be a literal file name),
          // except where the tag can only name an entity: then a missing name is a dangling reference
          // (an OutStream's <source> into a block loaded with <ExternalXML> is likely in that file; a ROM's
          // <Target> is a variable whatever the deck loads)
          const extBlock = to ? undefined : blocks.find(b => external.has(b))
          if (to || strictNameRef(from.block, c.tag, n.tag) || (extBlock && from.block === 'OutStreams' && c.tag === 'source')) {
            refs.push({ id: c.id, from: from.id, to: to?.id ?? null, role: c.tag, targetName: text, targetBlock: to?.block ?? extBlock ?? blocks[0],
              path: [...trail, c.tag].join(' / '), plain: true, ...(extBlock ? { external: external.get(extBlock) } : {}) })
          }
        }
        if (c.children.length) walk(c, [...trail, label])
      }
    }
    walk(node, [])
    if (from.block === 'OutStreams') {
      const seen = new Set<string | null>(refs.filter(r => r.from === from.id).map(r => r.to))
      const scan = (n: DeckNode) => {
        for (const c of n.children) {
          const m = !c.children.length ? PIPE_REF.exec(c.text) : null
          const to = m ? resolve(m[1], 'DataObjects') : null
          if (to && !seen.has(to.id)) {
            seen.add(to.id)
            refs.push({ id: c.id, from: from.id, to: to.id, role: 'source', targetName: to.name, targetBlock: 'DataObjects', path: 'plotSettings', implicit: true })
          } else if (m && !to && external.has('DataObjects') && !seen.has(`external:${m[1]}`)) {
            // its data object is in a file this deck loads: the plot has its source, from there
            seen.add(`external:${m[1]}`)
            refs.push({ id: c.id, from: from.id, to: null, role: 'source', targetName: m[1], targetBlock: 'DataObjects', path: 'plotSettings', implicit: true, external: external.get('DataObjects') })
          }
          scan(c)
        }
      }
      scan(node)
    }
  }
  return refs
}

export function findById(root: DeckNode, id: string): DeckNode | null {
  if (root.id === id) return root
  for (const c of root.children) {
    const hit = findById(c, id)
    if (hit) return hit
  }
  return null
}

// ---- ports: which references an entity can make, from its schema ----------------------------
export interface PortSpec {
  role: string            // tag written into the deck (Input, Model, distribution, ...)
  accepts: string[]       // blocks it can point at
  many: boolean           // more than one wire allowed
  required: boolean
  under?: string          // parent tag the reference is written inside (e.g. variable for distribution)
  write?: boolean         // data flows out of this entity into the target (a Step's Output)
}

// Where each Step role can point (RAVEN's Step docs: Input/Output take DataObjects, Files, Databases, ...).
const STEP_PORTS: PortSpec[] = [
  { role: 'Input', accepts: ['DataObjects', 'Files', 'Databases', 'Models'], many: true, required: true },
  { role: 'Model', accepts: ['Models'], many: false, required: true },
  { role: 'Sampler', accepts: ['Samplers'], many: false, required: false },
  { role: 'Optimizer', accepts: ['Optimizers'], many: false, required: false },
  { role: 'Function', accepts: ['Functions'], many: false, required: false },
  { role: 'Output', accepts: ['DataObjects', 'OutStreams', 'Databases', 'Files', 'Models'], many: true, required: true, write: true },
  { role: 'SolutionExport', accepts: ['DataObjects'], many: false, required: false, write: true },
]
const STEP_REQUIRED: Record<string, string[]> = {
  MultiRun: ['Input', 'Model', 'Output'],
  SingleRun: ['Input', 'Model', 'Output'],
  RomTrainer: ['Input', 'Output'],
  PostProcess: ['Input', 'Model', 'Output'],
  IOStep: ['Input', 'Output'],
}
const TYPED_PORTS: Record<string, PortSpec> = {
  TargetEvaluation: { role: 'TargetEvaluation', accepts: ['DataObjects'], many: false, required: false },
  Restart: { role: 'Restart', accepts: ['DataObjects'], many: false, required: false },
  ConstantSource: { role: 'ConstantSource', accepts: ['DataObjects', 'Files'], many: true, required: false },
  ROM: { role: 'ROM', accepts: ['Models'], many: false, required: false },
  Constraint: { role: 'Constraint', accepts: ['Functions'], many: true, required: false },
  ImplicitConstraint: { role: 'ImplicitConstraint', accepts: ['Functions'], many: true, required: false },
  Sampler: { role: 'Sampler', accepts: ['Samplers'], many: false, required: false },
  Function: { role: 'Function', accepts: ['Functions'], many: false, required: false },
  Source: { role: 'Source', accepts: ['DataObjects', 'Files'], many: false, required: false },
  Model: { role: 'Model', accepts: ['Models'], many: true, required: false },
  Metric: { role: 'Metric', accepts: ['Metrics'], many: true, required: false },
  StoppingFunction: { role: 'StoppingFunction', accepts: ['Functions'], many: false, required: false },
  ControlFunction: { role: 'ControlFunction', accepts: ['Functions'], many: false, required: false },
}

export function portsFor(block: string, type: string, spec?: { children: { name: string; attributes: { name: string }[]; minOccurs?: number }[] }): PortSpec[] {
  if (block === 'Steps') {
    const req = STEP_REQUIRED[type] ?? []
    return STEP_PORTS.map(p => ({ ...p, required: req.includes(p.role) }))
  }
  const ports: PortSpec[] = []
  if (spec) {
    for (const c of spec.children) {
      const attrs = new Set(c.attributes.map(a => a.name))
      if (attrs.has('class') && attrs.has('type') && TYPED_PORTS[c.name]) {
        ports.push({ ...TYPED_PORTS[c.name], required: (c.minOccurs ?? 0) > 0 })
      }
    }
  }
  if (block === 'Samplers' || block === 'Optimizers') {
    ports.unshift({ role: 'distribution', accepts: ['Distributions'], many: true, required: false, under: 'variable' })
  }
  if (block === 'OutStreams' && !ports.some(p => p.role === 'source')) ports.unshift({ role: 'source', accepts: ['DataObjects', 'Databases', 'Models'], many: true, required: true })
  // one port per role, whatever source listed it first
  return ports.filter((p, i) => ports.findIndex(q => q.role === p.role) === i)
}

export const isTypedRole = (role: string) => !NAME_REFS[role]

// Ports an entity shows: its schema ports plus any role it already uses that the schema list misses
// (so every reference in a deck has somewhere to attach).
export function portsWithRefs(entity: Entity, spec: Parameters<typeof portsFor>[2], refs: Ref[]): PortSpec[] {
  const ports = portsFor(entity.block, entity.type, spec)
  for (const r of refs) {
    if (r.from === entity.id && !ports.some(p => p.role === r.role)) {
      ports.push({ role: r.role, accepts: r.targetBlock ? [r.targetBlock] : [], many: true, required: false })
    }
  }
  return ports
}

// The port a connection between two entities should use, trying the user's chosen port first.
// from = the entity that will hold the reference. Returns null when nothing fits.
export interface Wiring { from: Entity; port: PortSpec; to: Entity }
export function resolveWiring(a: Entity, aPorts: PortSpec[], b: Entity, bPorts: PortSpec[], prefer?: { entity: string; role: string }): Wiring | null {
  if (a.id === b.id) return null
  const fits = (holder: Entity, ports: PortSpec[], other: Entity) => ports.filter(p => p.accepts.includes(other.block))
  if (prefer) {
    const [holder, ports, other] = prefer.entity === a.id ? [a, aPorts, b] : [b, bPorts, a]
    const port = ports.find(p => p.role === prefer.role)
    return port && port.accepts.includes(other.block) ? { from: holder, port, to: other } : null
  }
  // prefer a required port that is still free, then any read port, then a write port
  const options: Wiring[] = [
    ...fits(a, aPorts, b).map(port => ({ from: a, port, to: b })),
    ...fits(b, bPorts, a).map(port => ({ from: b, port, to: a })),
  ]
  if (!options.length) return null
  const score = (w: Wiring) => (w.port.required ? 0 : 2) + (w.port.write ? 1 : 0)
  return options.sort((x, y) => score(x) - score(y))[0]
}

// ---- mutations: wiring the canvas writes the deck ------------------------------------------
export function addRef(deck: DeckNode, from: Entity, port: PortSpec, to: Entity, varName?: string): DeckNode {
  // the same reference twice means nothing to RAVEN; keep the deck as it is
  // (a distribution may feed several variables, so it only counts as the same under the same variable)
  const vname = port.under === 'variable' ? (varName || to.name.replace(/_?dist$/i, '') || to.name) : null
  if (refsOf(deck).some(r => r.from === from.id && r.role === port.role && r.to === to.id && !r.implicit
    && (vname === null || r.path.startsWith(`variable[${vname}]`)))) return deck
  return updateNode(deck, from.id, n => {
    if (port.under === 'variable') {
      // a distribution reference lives inside a <variable>; make one named after the distribution
      const vname = varName || to.name.replace(/_?dist$/i, '') || to.name
      const existing = n.children.find(c => c.tag === 'variable' && c.attrs.name === vname)
      if (existing) {
        return { ...n, children: n.children.map(c => c === existing
          ? { ...c, children: [...c.children.filter(k => k.tag !== 'distribution'), makeNode('distribution', {}, to.name)] } : c) }
      }
      const variable = makeNode('variable', { name: vname }, '', [makeNode('distribution', {}, to.name)])
      const at = n.children.findIndex(c => c.tag === 'constant')
      const children = [...n.children]
      children.splice(at < 0 ? children.length : at, 0, variable)
      return { ...n, children }
    }
    const ref = isTypedRole(port.role)
      ? makeNode(port.role, { class: to.block, type: to.type }, to.name)
      : makeNode(port.role, {}, to.name)
    let children = port.many ? n.children : n.children.filter(c => c.tag !== port.role)
    // keep a Step's children in RAVEN's conventional order
    if (from.block === 'Steps') {
      const order = STEP_PORTS.map(p => p.role)
      const rank = (tag: string) => { const i = order.indexOf(tag); return i < 0 ? 99 : i }
      const at = children.findIndex(c => rank(c.tag) > rank(port.role))
      children = [...children]
      children.splice(at < 0 ? children.length : at, 0, ref)
      return { ...n, children }
    }
    return { ...n, children: [...children, ref] }
  })
}

export function removeRef(deck: DeckNode, refId: string): DeckNode {
  const strip = (n: DeckNode): DeckNode => {
    if (!n.children.some(c => c.id === refId || containsId(c, refId))) return n
    const children = n.children
      .filter(c => c.id !== refId)
      .map(c => {
        const next = strip(c)
        // a <variable> whose only content was the removed <distribution> goes with it
        return next !== c && next.tag === 'variable' && !next.children.length ? null : next
      })
      .filter((c): c is DeckNode => c !== null)
    return { ...n, children }
  }
  return strip(deck)
}

function containsId(n: DeckNode, id: string): boolean {
  return n.children.some(c => c.id === id || containsId(c, id))
}

// Rename an entity and every reference to it, so wires survive renames. A reference names it as its
// whole text; plot settings name a data object before the first | ("samples|Output|y"), and only that
// name changes (in every plot setting, not just the one the canvas draws a wire for).
export function renameEntity(deck: DeckNode, entity: Entity, next: string): DeckNode {
  const refs = refsOf(deck).filter(r => r.to === entity.id && !r.implicit)
  let out = updateNode(deck, entity.id, n => ({ ...n, attrs: { ...n.attrs, name: next } }))
  for (const r of refs) out = updateNode(out, r.id, n => ({ ...n, text: next }))
  if (entity.block === 'DataObjects') {
    const streams = blockNode(out, 'OutStreams')
    const to = (name: string) => (name === entity.name ? next : undefined)
    const walk = (n: DeckNode): DeckNode => {
      if (!n.children.length) {
        const text = renamePipeRefs(n.text, to)
        return text === n.text ? n : { ...n, text }
      }
      const children = n.children.map(walk)
      return children.every((c, i) => c === n.children[i]) ? n : { ...n, children }
    }
    if (streams) out = updateNode(out, streams.id, walk)
  }
  // RunInfo/Sequence lists Step names
  if (entity.block === 'Steps') {
    const runInfo = out.children.find(c => c.tag === 'RunInfo')
    const seq = runInfo?.children.find(c => c.tag === 'Sequence')
    if (seq) out = updateNode(out, seq.id, n => ({ ...n, text: n.text.split(',').map(s => (s.trim() === entity.name ? next : s.trim())).join(',') }))
  }
  return out
}

export function uniqueName(deck: DeckNode, base: string): string {
  const taken = new Set(entitiesOf(deck).map(e => e.name))
  const stem = base.charAt(0).toLowerCase() + base.slice(1)
  if (!taken.has(stem)) return stem
  for (let i = 2; ; i++) if (!taken.has(`${stem}${i}`)) return `${stem}${i}`
}

export function blockNode(deck: DeckNode, block: string): DeckNode | undefined {
  return deck.children.find(c => c.tag === block)
}

// Insert an entity into its block (creating the block in RAVEN's usual order if needed).
const BLOCK_ORDER = ['RunInfo', 'TestInfo', 'Files', 'Models', 'Distributions', 'Samplers', 'Optimizers', 'Functions',
  'Metrics', 'Steps', 'DataObjects', 'Databases', 'OutStreams', 'VariableGroups']
export function insertEntity(deck: DeckNode, block: string, entity: DeckNode): DeckNode {
  const existing = blockNode(deck, block)
  if (existing) return updateNode(deck, existing.id, n => ({ ...n, children: [...n.children, entity] }))
  const fresh = makeNode(block, {}, '', [entity])
  const rank = (t: string) => { const i = BLOCK_ORDER.indexOf(t); return i < 0 ? 99 : i }
  const children = [...deck.children]
  const at = children.findIndex(c => rank(c.tag) > rank(block))
  children.splice(at < 0 ? children.length : at, 0, fresh)
  return { ...deck, children }
}

export function removeEntity(deck: DeckNode, entity: Entity): DeckNode {
  // dangling references stay (they show as broken wires the user can fix); the Sequence drops the step
  let out = deck
  const block = blockNode(out, entity.block)
  if (block) out = updateNode(out, block.id, n => ({ ...n, children: n.children.filter(c => c.id !== entity.id) }))
  if (entity.block === 'Steps') {
    const seq = out.children.find(c => c.tag === 'RunInfo')?.children.find(c => c.tag === 'Sequence')
    if (seq) out = updateNode(out, seq.id, n => ({ ...n, text: n.text.split(',').map(s => s.trim()).filter(s => s && s !== entity.name).join(',') }))
  }
  return out
}

export function sequenceOf(deck: DeckNode): string[] {
  const seq = deck.children.find(c => c.tag === 'RunInfo')?.children.find(c => c.tag === 'Sequence')
  return (seq?.text ?? '').split(',').map(s => s.trim()).filter(Boolean)
}

export function setSequence(deck: DeckNode, names: string[]): DeckNode {
  let runInfo = deck.children.find(c => c.tag === 'RunInfo')
  let out = deck
  if (!runInfo) {
    runInfo = makeNode('RunInfo', {}, '', [])
    out = { ...out, children: [runInfo, ...out.children] }
  }
  const seq = runInfo.children.find(c => c.tag === 'Sequence')
  if (seq) return updateNode(out, seq.id, n => ({ ...n, text: names.join(',') }))
  return updateNode(out, runInfo.id, n => ({ ...n, children: [...n.children, makeNode('Sequence', {}, names.join(','))] }))
}

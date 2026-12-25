// What still needs the user's attention, per entity: required fields left empty (from the schema),
// required Step connections not made, references to names that do not exist, and errors RAVEN's
// own validator reported. Live issues need no server round trip; validator errors arrive on Validate.
import type { DeckNode, NodeSpec, ValidationResult } from './types'
import type { Entity, Ref } from './graph'
import { findById, portsFor } from './graph'

export interface Issue {
  entityId: string | null
  nodeId?: string
  kind: 'missing' | 'port' | 'dangling' | 'untyped' | 'error'
  message: string
  field?: string
  fixType?: string   // untyped: the type of the entity the reference already finds
}

// attributes RAVEN reads as given even when empty: a subType left empty, and the type of a Files reference
// (a step's <Input class="Files" type="">: files have no type)
function emptyAllowed(name: string, node: DeckNode): boolean {
  return name === 'subType' || (name === 'type' && node.attrs.class === 'Files')
}

export function missingFields(node: DeckNode, spec: NodeSpec | undefined, trail = ''): { field: string; nodeId: string }[] {
  if (!spec) return []
  const out: { field: string; nodeId: string }[] = []
  for (const a of spec.attributes) {
    const v = node.attrs[a.name]
    if (a.required && (v === undefined || (!v.trim() && !emptyAllowed(a.name, node)))) out.push({ field: `${trail}${a.name}`, nodeId: node.id })
  }
  if (spec.contentType.type && !spec.children.length && !node.children.length && node.text.trim() === '' && trail) {
    // a required leaf left empty
    out.push({ field: trail.replace(/ \/ $/, ''), nodeId: node.id })
  }
  for (const c of spec.children) {
    const present = node.children.filter(n => n.tag === c.name)
    if ((c.minOccurs ?? 0) > 0 && !present.length && !(c.attributes.some(a => a.name === 'class'))) {
      out.push({ field: `${trail}${c.name}`, nodeId: node.id })
    }
    for (const p of present) out.push(...missingFields(p, c, `${trail}${c.name} / `).filter(m => m.field !== `${trail}${c.name}` || (c.minOccurs ?? 0) > 0))
  }
  return out
}

// plot subTypes that name their data in other tags, not <source> (SyntheticCloud: <training>, <samples>)
const NO_SOURCE = new Set(['SyntheticCloud'])

export function entityIssues(entity: Entity, node: DeckNode, spec: NodeSpec | undefined, refs: Ref[], entities: Entity[] = []): Issue[] {
  const mine = refs.filter(r => r.from === entity.id)
  // a reference that finds its entity by name but does not say its type: RAVEN needs the type, and the
  // entity it points at already has one, so offer that instead of a bare "type is required"
  const untyped: Issue[] = []
  // (plain-name references, <distribution>dist1</distribution>, and names read from plot settings have no type)
  for (const r of mine.filter(r => r.to && !r.plain && !r.implicit)) {
    const refNode = findById(node, r.id)
    const target = entities.find(e => e.id === r.to)
    if (!refNode || !target || refNode.attrs.class === 'Files' || (refNode.attrs.type ?? '').trim()) continue
    untyped.push({ entityId: entity.id, nodeId: r.id, kind: 'untyped', field: `${r.role} / type`, fixType: target.type,
      message: `${r.role} names "${r.targetName}" but not its type (${target.type})` })
  }
  const typedLater = new Set(untyped.map(u => u.nodeId))
  const issues: Issue[] = [...missingFields(node, spec).filter(m => !(typedLater.has(m.nodeId) && /(^|\/ )type$/.test(m.field))).map(m => ({
    entityId: entity.id, nodeId: m.nodeId, kind: 'missing' as const, field: m.field, message: `${m.field} is required`,
  })), ...untyped]
  for (const p of portsFor(entity.block, entity.type, spec)) {
    if (p.role === 'source' && NO_SOURCE.has(entity.subType ?? '')) continue
    if (p.required && !mine.some(r => r.role === p.role)) {
      issues.push({ entityId: entity.id, kind: 'port', field: p.role, message: `connect a ${p.role.toLowerCase()} (${p.accepts.join(' or ')})` })
    }
  }
  // a name in a block loaded with <ExternalXML> is likely in that file: a note (refs carry it), not an issue
  for (const r of mine.filter(r => !r.to && !r.external)) {
    issues.push({ entityId: entity.id, nodeId: r.id, kind: 'dangling', field: r.role, message: `${r.plain ? r.path : r.role} points at "${r.targetName}", which is not in this deck` })
  }
  // RAVEN (Steps/MultiRun.py) refuses a data object that is both an Input and an Output of a MultiRun
  if (entity.block === 'Steps' && entity.type === 'MultiRun') {
    const inputs = new Set(mine.filter(r => r.role === 'Input' && r.targetBlock === 'DataObjects' && r.to).map(r => r.to))
    for (const r of mine.filter(r => r.role === 'Output' && r.targetBlock === 'DataObjects' && r.to && inputs.has(r.to))) {
      issues.push({ entityId: entity.id, nodeId: r.id, kind: 'error', field: 'Input', message:
        `"${r.targetName}" is both an Input and an Output; RAVEN does not allow that in a MultiRun. Give the step a separate input data object (a placeholder PointSet with the same Input variables).` })
    }
  }
  return issues
}

const PATH = /^Simulation\.(\w+)\.(\w+)(?:\[([^\]]+)\])?/

export function validatorIssues(result: ValidationResult | null, entities: Entity[]): Issue[] {
  if (!result) return []
  return result.errors.map(e => {
    const m = PATH.exec(e.path)
    const hit = m ? entities.find(x => x.block === m[1] && x.type === m[2] && (!m[3] || x.name === m[3])) : undefined
    const where = m ? e.path.slice(m[0].length).replace(/^\./, '').replace(/\./g, ' / ') : ''
    return { entityId: hit?.id ?? null, kind: 'error' as const, field: where || undefined, message: e.message + (hit || !e.path ? '' : ` (${e.path})`) }
  })
}

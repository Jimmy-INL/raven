// Places still to fill in a node: required attributes that are empty, required children that are
// missing, and present leaf nodes whose text is empty (an empty <WorkingDir/>, <Input/>...). Used by
// the XML preview to mark what a freshly added block needs, and by "Next blank" to walk the deck.
import type { DeckNode, NodeSpec } from './types'
import { entitiesOf, findById } from './graph'
import { PALETTE_ORDER } from './blocks'

export interface Blank {
  nodeId: string        // the node the blank is in
  path: string          // e.g. "samplerInit / limit" or "@name"
  kind: 'attribute' | 'child' | 'text'
  name: string          // attribute or tag name
}

// attributes RAVEN reads as given even when empty (the same rule as lib/issues.ts): a subType left
// empty (an ExternalModel's subType=""), and the type of a Files reference (<Input class="Files" type="">)
const emptyAllowed = (name: string, node: DeckNode) => name === 'subType' || (name === 'type' && node.attrs.class === 'Files')

export function blanksOf(node: DeckNode, spec: NodeSpec | undefined, trail: string[] = []): Blank[] {
  const out: Blank[] = []
  const here = trail.join(' / ')
  const at = (s: string) => (here ? `${here} / ${s}` : s)
  if (spec) {
    for (const a of spec.attributes) {
      const v = node.attrs[a.name]
      if (a.required && (v === undefined || (!v.trim() && !emptyAllowed(a.name, node)))) out.push({ nodeId: node.id, path: at(`@${a.name}`), kind: 'attribute', name: a.name })
    }
    for (const c of spec.children) {
      if ((c.minOccurs ?? 0) > 0 && !node.children.some(n => n.tag === c.name)) out.push({ nodeId: node.id, path: at(c.name), kind: 'child', name: c.name })
    }
  }
  // the node itself is a list (a <Group> of variables) and its text is empty
  if (spec && !node.children.length && spec.contentType?.type?.includes('List') && !node.text.trim()) {
    out.push({ nodeId: node.id, path: here || node.tag, kind: 'text', name: node.tag })
  }
  for (const child of node.children) {
    const childSpec = spec?.children.find(c => c.name === child.tag)
    if (!child.children.length) {
      // a leaf that takes a value (it has a content type, or no spec says otherwise) but has none; a
      // spec node with no content type is a flag such as <Strict/> and is complete when empty
      const takesText = childSpec ? childSpec.contentType?.type != null : true
      // a value of spaces is deliberate (see parseXML), not a blank
      if (takesText && !child.text.length && !Object.keys(child.attrs).length) {
        out.push({ nodeId: child.id, path: at(child.tag), kind: 'text', name: child.tag })
      }
    }
    out.push(...blanksOf(child, childSpec, [...trail, child.tag]).filter(b => b.nodeId !== child.id || b.kind !== 'text'))
  }
  return out
}

// ---- the whole deck -------------------------------------------------------------------------------
// Every blank in the deck, in the order the Outline lists things: the deck sections first (RunInfo,
// TestInfo, each variable Group), then Steps, then the other blocks in palette order. `entityId` is
// what to select to edit the blank (the entity, the section, or the Group).
export interface DeckBlank extends Blank {
  entityId: string
  label: string         // what the entity is called, for the top bar: "mc", "RunInfo"
  key: string           // stable across re-renders while the blank stays unfilled
}

// spec of a deck section ('RunInfo', 'VariableGroups'...) or of an entity in an entity block
export interface DeckSpecs {
  section: (tag: string) => NodeSpec | undefined
  entity: (block: string, type: string, subType?: string) => NodeSpec | undefined
}

const SECTIONS = ['RunInfo', 'TestInfo', 'VariableGroups']

export function blanksOfDeck(deck: DeckNode, specs: DeckSpecs): DeckBlank[] {
  const out: DeckBlank[] = []
  const add = (entityId: string, label: string, list: Blank[]) => {
    for (const b of list) out.push({ ...b, entityId, label, key: `${entityId}|${b.nodeId}|${b.kind}|${b.name}` })
  }
  for (const tag of SECTIONS) {
    for (const sec of deck.children.filter(c => c.tag === tag)) {
      const spec = specs.section(tag)
      if (tag !== 'VariableGroups') { add(sec.id, tag, blanksOf(sec, spec)); continue }
      // each Group is selected (and edited) on its own
      const groupSpec = spec?.children.find(c => c.name === 'Group')
      for (const g of sec.children) add(g.id, g.attrs.name || g.tag, blanksOf(g, groupSpec))
    }
  }
  const entities = entitiesOf(deck)
  for (const block of ['Steps', ...PALETTE_ORDER.filter(b => b !== 'Steps')]) {
    for (const e of entities.filter(x => x.block === block)) {
      const node = findById(deck, e.id)
      if (node) add(e.id, e.name || e.type, blanksOf(node, specs.entity(e.block, e.type, e.subType)))
    }
  }
  return out
}

// Where "Next blank" goes from here. `last` is the blank it went to before (null at first); when that
// blank has since been filled, the list has shifted and the one now at its index is the next. When
// the user has selected something else in between, it starts from that entity's first blank.
// Cycles at both ends. Returns -1 when there are no blanks.
export function stepBlank(blanks: DeckBlank[], last: { key: string; index: number; entityId: string } | null,
  dir: 1 | -1, selected: string | null = null): number {
  const n = blanks.length
  if (!n) return -1
  const wrap = (i: number) => ((i % n) + n) % n
  const moved = selected != null && last != null && selected !== last.entityId
  if (last && !moved) {
    const still = blanks[last.index]?.key === last.key
    return wrap(still || dir < 0 ? last.index + dir : last.index)
  }
  if (selected != null) {
    const first = blanks.findIndex(b => b.entityId === selected)
    if (first >= 0) return dir > 0 ? first : blanks.map(b => b.entityId).lastIndexOf(selected)
  }
  return dir > 0 ? 0 : n - 1
}

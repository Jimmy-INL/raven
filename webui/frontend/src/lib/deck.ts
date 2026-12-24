// Deck model <-> XML. Every mode edits the same DeckNode tree; XML is only produced at the edges
// (XML view, validate, save), so switching modes never loses information.
import type { DeckNode, NodeSpec } from './types'

let counter = 0
export const newId = () => `n${++counter}`

export function makeNode(tag: string, attrs: Record<string, string> = {}, text = '', children: DeckNode[] = []): DeckNode {
  return { id: newId(), tag, attrs, text, children }
}

export function parseXML(xml: string): DeckNode {
  const doc = new DOMParser().parseFromString(xml, 'application/xml')
  const err = doc.querySelector('parsererror')
  if (err) throw new Error(err.textContent ?? 'XML parse error')
  const walk = (el: Element): DeckNode => {
    const attrs: Record<string, string> = {}
    for (const a of Array.from(el.attributes)) attrs[a.name] = a.value
    const children = Array.from(el.children).map(walk)
    // whitespace on one line is kept as written: <text> </text> is a deliberate blank (a plot title
    // RAVEN must not fill in), and RAVEN fails on the <text/> that trimming it would write back
    const raw = children.length ? '' : (el.textContent ?? '')
    const text = raw.trim() || (/^[ \t]+$/.test(raw) ? raw : '')
    return makeNode(el.tagName, attrs, text, children)
  }
  return walk(doc.documentElement)
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const escAttr = (s: string) => esc(s).replace(/"/g, '&quot;')

export function toXML(node: DeckNode, indent = ''): string {
  const attrs = Object.entries(node.attrs).map(([k, v]) => ` ${k}="${escAttr(v)}"`).join('')
  if (!node.children.length) {
    return node.text ? `${indent}<${node.tag}${attrs}>${esc(node.text)}</${node.tag}>` : `${indent}<${node.tag}${attrs}/>`
  }
  const inner = node.children.map(c => toXML(c, indent + '  ')).join('\n')
  return `${indent}<${node.tag}${attrs}>\n${inner}\n${indent}</${node.tag}>`
}

export function emptyDeck(): DeckNode {
  return makeNode('Simulation', { verbosity: 'debug' }, '', [
    makeNode('RunInfo', {}, '', [makeNode('WorkingDir', {}, 'work'), makeNode('Sequence', {}, ''), makeNode('batchSize', {}, '1')]),
  ])
}

// Comments and the XML declaration are dropped by parseXML; TestInfo is kept as a plain node.

export function findNode(root: DeckNode, id: string): DeckNode | null {
  if (root.id === id) return root
  for (const c of root.children) {
    const hit = findNode(c, id)
    if (hit) return hit
  }
  return null
}

export function findParent(root: DeckNode, id: string): DeckNode | null {
  for (const c of root.children) {
    if (c.id === id) return root
    const hit = findParent(c, id)
    if (hit) return hit
  }
  return null
}

// Immutable update of one node by id.
export function updateNode(root: DeckNode, id: string, fn: (n: DeckNode) => DeckNode): DeckNode {
  if (root.id === id) return fn(root)
  let changed = false
  const children = root.children.map(c => {
    const next = updateNode(c, id, fn)
    if (next !== c) changed = true
    return next
  })
  return changed ? { ...root, children } : root
}

export function removeNode(root: DeckNode, id: string): DeckNode {
  const children = root.children.filter(c => c.id !== id).map(c => removeNode(c, id))
  return { ...root, children }
}

// A new node pre-filled from its spec: required attributes and required children appear,
// so the user sees immediately what must be filled.
export function scaffold(spec: NodeSpec, depth = 0): DeckNode {
  const attrs: Record<string, string> = {}
  for (const a of spec.attributes) if (a.required) attrs[a.name] = a.default ?? ''
  const children = depth < 3 ? spec.children.filter(c => (c.minOccurs ?? 0) > 0).map(c => scaffold(c, depth + 1)) : []
  return makeNode(spec.name, attrs, '', children)
}

// Fields that are required by the spec but empty or missing in the node.
export function missingRequired(node: DeckNode, spec: NodeSpec | undefined): string[] {
  if (!spec) return []
  const missing = spec.attributes.filter(a => a.required && !(node.attrs[a.name] ?? '').trim()).map(a => `@${a.name}`)
  for (const c of spec.children) {
    if ((c.minOccurs ?? 0) > 0 && !node.children.some(n => n.tag === c.name)) missing.push(`<${c.name}>`)
  }
  return missing
}

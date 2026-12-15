// Places still to fill in a node: required attributes that are empty, required children that are
// missing, and present leaf nodes whose text is empty (an empty <WorkingDir/>, <Input/>...). Used by
// the XML preview to mark what a freshly added block needs.
import type { DeckNode, NodeSpec } from './types'

export interface Blank {
  nodeId: string        // the node the blank is in
  path: string          // e.g. "samplerInit / limit" or "@name"
  kind: 'attribute' | 'child' | 'text'
  name: string          // attribute or tag name
}

export function blanksOf(node: DeckNode, spec: NodeSpec | undefined, trail: string[] = []): Blank[] {
  const out: Blank[] = []
  const here = trail.join(' / ')
  const at = (s: string) => (here ? `${here} / ${s}` : s)
  if (spec) {
    for (const a of spec.attributes) {
      if (a.required && !(node.attrs[a.name] ?? '').trim()) out.push({ nodeId: node.id, path: at(`@${a.name}`), kind: 'attribute', name: a.name })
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
      // a leaf that takes a value (it has a content type, or no spec says otherwise) but has none
      const takesText = childSpec ? childSpec.contentType?.type != null || !childSpec.children.length : true
      if (takesText && !child.text.trim() && !Object.keys(child.attrs).length) {
        out.push({ nodeId: child.id, path: at(child.tag), kind: 'text', name: child.tag })
      }
    }
    out.push(...blanksOf(child, childSpec, [...trail, child.tag]).filter(b => b.nodeId !== child.id || b.kind !== 'text'))
  }
  return out
}

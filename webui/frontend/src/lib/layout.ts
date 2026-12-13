// Automatic left-to-right layout following the data: distributions feed samplers, models and
// samplers feed steps, steps write data objects, data objects feed outputs and later steps.
// dagre orders the layers to keep wires short; entities with no wires yet sit in a tray row
// under the graph, grouped by block. Positions the user dragged always win.
import dagre from '@dagrejs/dagre'
import type { Entity, Ref } from './graph'
import { PALETTE_ORDER } from './blocks'

export const NODE_W = 232
export const NODE_H = 110

export function flowEdge(r: Ref): [string, string] | null {
  if (!r.to) return null
  return r.role === 'Output' || r.role === 'SolutionExport' ? [r.from, r.to] : [r.to, r.from]
}

export function autoLayout(entities: Entity[], refs: Ref[], heights: Record<string, number> = {}): Record<string, { x: number; y: number }> {
  const g = new dagre.graphlib.Graph()
  g.setGraph({ rankdir: 'LR', nodesep: 26, ranksep: 110, marginx: 40, marginy: 40, ranker: 'network-simplex' })
  g.setDefaultEdgeLabel(() => ({}))
  const linked = new Set<string>()
  for (const r of refs) {
    const e = flowEdge(r)
    if (!e || e[0] === e[1]) continue
    linked.add(e[0]); linked.add(e[1])
  }
  for (const e of entities) if (linked.has(e.id)) g.setNode(e.id, { width: NODE_W, height: heights[e.id] ?? NODE_H })
  for (const r of refs) {
    const e = flowEdge(r)
    if (e && e[0] !== e[1] && linked.has(e[0]) && linked.has(e[1])) g.setEdge(e[0], e[1])
  }
  dagre.layout(g)
  const out: Record<string, { x: number; y: number }> = {}
  let bottom = 40
  for (const id of g.nodes()) {
    const n = g.node(id)
    out[id] = { x: n.x - NODE_W / 2, y: n.y - n.height / 2 }
    bottom = Math.max(bottom, n.y + n.height / 2)
  }
  // tray for unconnected entities
  const loose = entities.filter(e => !linked.has(e.id))
    .sort((a, b) => PALETTE_ORDER.indexOf(a.block) - PALETTE_ORDER.indexOf(b.block))
  const top = linked.size ? bottom + 80 : 40
  loose.forEach((e, i) => { out[e.id] = { x: 40 + (i % 5) * (NODE_W + 32), y: top + Math.floor(i / 5) * (NODE_H + 32) } })
  return out
}

// Automatic left-to-right layout following the data: distributions feed samplers, models and
// samplers feed steps, steps write data objects, data objects feed outputs and later steps.
// dagre orders the layers to keep wires short; entities with no wires yet sit in a tray row
// under the graph, grouped by block. Positions the user dragged always win.
import dagre from '@dagrejs/dagre'
import { BLOCK_RANK, type Entity, type Ref } from './graph'
import { PALETTE_ORDER } from './blocks'

export const NODE_W = 232
export const NODE_H = 110

export function flowEdge(r: Ref): [string, string] | null {
  if (!r.to) return null
  return r.role === 'Output' || r.role === 'SolutionExport' ? [r.from, r.to] : [r.to, r.from]
}

type Box = { x: number; y: number; w: number; h: number }
const GAP = 24

function hits(a: Box, b: Box) {
  return a.x < b.x + b.w + GAP && b.x < a.x + a.w + GAP && a.y < b.y + b.h + GAP && b.y < a.y + a.h + GAP
}

/**
 * Move nodes the least possible so no two overlap, using their real (measured) sizes; the automatic
 * layout only has estimates, and nodes grow when ports or summaries are shown. Nodes in `pinned`
 * (placed by the user) never move; the rest, top to bottom, slide down just below what they hit.
 * Returns only the positions that changed.
 */
export function resolveOverlaps(
  pos: Record<string, { x: number; y: number }>,
  size: Record<string, { w: number; h: number }>,
  pinned: Set<string> = new Set(),
): Record<string, { x: number; y: number }> {
  const ids = Object.keys(pos).filter(id => size[id])
  const box = (id: string): Box => ({ ...pos[id], ...size[id] })
  const placed: Box[] = ids.filter(id => pinned.has(id)).map(box)
  const moved: Record<string, { x: number; y: number }> = {}
  const free = ids.filter(id => !pinned.has(id)).sort((a, b) => pos[a].y - pos[b].y || pos[a].x - pos[b].x)
  for (const id of free) {
    const b = box(id)
    for (let guard = 0; guard < 500; guard++) {
      const hit = placed.find(p => hits(b, p))
      if (!hit) break
      b.y = hit.y + hit.h + GAP
    }
    placed.push(b)
    if (b.y !== pos[id].y) moved[id] = { x: b.x, y: b.y }
  }
  return moved
}

/**
 * References that close a loop in the data flow, which no left-to-right drawing can show without one
 * wire running backwards. Example: a LimitSurfaceSearch sampler drives a MultiRun that writes
 * `samples`, and the sampler reads `samples` back as its TargetEvaluation. The edge to drop is the
 * one that goes *against* the usual block order (a DataObject feeding a Sampler), so the main flow
 * (sampler -> step -> data) stays left to right and only the feedback wire loops back.
 */
export function feedbackRefs(entities: Entity[], refs: Ref[]): Set<string> {
  const block = new Map(entities.map(e => [e.id, e.block]))
  const rank = (id: string) => BLOCK_RANK[block.get(id) ?? ''] ?? 3
  const edges = refs.map(r => ({ r, e: flowEdge(r) })).filter((x): x is { r: Ref; e: [string, string] } => !!x.e && x.e[0] !== x.e[1])
  // try edges that run against block order first, then the rest
  const order = [...edges].sort((a, b) => (rank(b.e[0]) - rank(b.e[1])) - (rank(a.e[0]) - rank(a.e[1])))
  const dropped = new Set<string>()
  const reaches = (from: string, to: string) => {
    const seen = new Set<string>([from]); const stack = [from]
    while (stack.length) {
      const n = stack.pop()!
      if (n === to) return true
      for (const x of edges) if (!dropped.has(x.r.id) && x.e[0] === n && !seen.has(x.e[1])) { seen.add(x.e[1]); stack.push(x.e[1]) }
    }
    return false
  }
  // an edge u->v is on a cycle when v reaches u; drop the most "backward" such edge until none remain
  for (let guard = 0; guard < edges.length; guard++) {
    const cyc = order.find(x => !dropped.has(x.r.id) && reaches(x.e[1], x.e[0]))
    if (!cyc) break
    dropped.add(cyc.r.id)
  }
  return dropped
}

export function autoLayout(entities: Entity[], refs: Ref[], heights: Record<string, number> = {}): Record<string, { x: number; y: number }> {
  const g = new dagre.graphlib.Graph()
  g.setGraph({ rankdir: 'LR', nodesep: 36, ranksep: 120, marginx: 40, marginy: 40, ranker: 'network-simplex' })
  g.setDefaultEdgeLabel(() => ({}))
  const feedback = feedbackRefs(entities, refs)
  const linked = new Set<string>()
  for (const r of refs) {
    const e = flowEdge(r)
    if (!e || e[0] === e[1]) continue
    linked.add(e[0]); linked.add(e[1])
  }
  for (const e of entities) if (linked.has(e.id)) g.setNode(e.id, { width: NODE_W, height: heights[e.id] ?? NODE_H })
  for (const r of refs) {
    const e = flowEdge(r)
    if (e && e[0] !== e[1] && linked.has(e[0]) && linked.has(e[1]) && !feedback.has(r.id)) g.setEdge(e[0], e[1])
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
  // rows as tall as their tallest node, so a tall tray node cannot run into the next row
  let rowTop = top, rowH = 0
  loose.forEach((e, i) => {
    if (i && i % 5 === 0) { rowTop += rowH + 32; rowH = 0 }
    out[e.id] = { x: 40 + (i % 5) * (NODE_W + 32), y: rowTop }
    rowH = Math.max(rowH, heights[e.id] ?? NODE_H)
  })
  return out
}

// ---- keep new nodes in view ------------------------------------------------------------------------
// After an add places nodes beside an anchor (companions, Create it), some may land off screen. Given the
// viewport (flow -> screen: s = p * zoom + offset), the canvas size and the flow rects of the anchor and the
// new nodes, return the viewport that shows them all, or null when every new node is already in view.
// It pans by the least amount that brings the whole group in; it zooms out only when the group cannot
// fit at the current zoom (then it centers the group), never below minZoom.
export interface Viewport { x: number; y: number; zoom: number }
export interface Rect { x: number; y: number; w: number; h: number }
export function revealViewport(vp: Viewport, size: { width: number; height: number }, anchor: Rect | null, added: Rect[],
  margin = 48, minZoom = 0.3): Viewport | null {
  if (!added.length) return null
  const inView = (r: Rect, z: Viewport) => {
    const x = r.x * z.zoom + z.x, y = r.y * z.zoom + z.y
    return x >= 0 && y >= 0 && x + r.w * z.zoom <= size.width && y + r.h * z.zoom <= size.height
  }
  if (added.every(r => inView(r, vp))) return null
  const all = anchor ? [anchor, ...added] : added
  const x0 = Math.min(...all.map(r => r.x)), y0 = Math.min(...all.map(r => r.y))
  const x1 = Math.max(...all.map(r => r.x + r.w)), y1 = Math.max(...all.map(r => r.y + r.h))
  const roomW = size.width - 2 * margin, roomH = size.height - 2 * margin
  const fit = Math.min(roomW / (x1 - x0), roomH / (y1 - y0))
  if (fit < vp.zoom) {
    const zoom = Math.max(minZoom, fit)
    return { zoom, x: size.width / 2 - ((x0 + x1) / 2) * zoom, y: size.height / 2 - ((y0 + y1) / 2) * zoom }
  }
  // least pan per axis that brings [lo, hi] (screen) inside [margin, extent - margin]
  const shift = (lo: number, hi: number, extent: number) => (lo < margin ? margin - lo : hi > extent - margin ? extent - margin - hi : 0)
  const dx = shift(x0 * vp.zoom + vp.x, x1 * vp.zoom + vp.x, size.width)
  const dy = shift(y0 * vp.zoom + vp.y, y1 * vp.zoom + vp.y, size.height)
  return dx || dy ? { x: vp.x + dx, y: vp.y + dy, zoom: vp.zoom } : null
}

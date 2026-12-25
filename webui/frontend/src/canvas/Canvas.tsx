// The whole deck as a live graph. Every gesture edits the deck:
//   drag from a port or socket            -> wire; the cursor is pulled onto the nearest port that
//                                            accepts it (magnetic snap) and shows what it will write
//   drop a wire on empty canvas           -> a quick-add menu of only the entity types that fit
//   drag a palette card onto the canvas   -> new entity, spring-landed where it was dropped
//   drag a palette card onto an entity    -> new entity, already wired to that entity
//   select a wire, Delete or the scissors -> reference removed from the deck
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background, BackgroundVariant, MiniMap, ReactFlow, useReactFlow, type Edge, type Node, type NodeChange,
  type OnConnectStartParams, type FinalConnectionState, applyNodeChanges, type InternalNode,
} from '@xyflow/react'
import { AnimatePresence, motion } from 'motion/react'
import { LayoutGrid, Maximize, Minus, Plus, Sparkles, Wand2 } from 'lucide-react'
import { useDeck } from '../lib/store'
import { useGraph } from '../lib/useGraph'
import { useSpecs, specKey } from '../lib/specs'
import { addRef, portsWithRefs, removeEntity, removeRef, resolveWiring, sequenceOf, type Entity, type PortSpec } from '../lib/graph'
import { autoLayout, feedbackRefs, flowEdge, NODE_H, NODE_W, resolveOverlaps, revealViewport } from '../lib/layout'
import { look, SETTINGS_BLOCKS } from '../lib/blocks'
import { newEntity, newSection } from '../lib/create'
import XmlPreview from './XmlPreview'
import CompanionHint from './CompanionHint'
import { EntityNode, nodeHeight, type EntityData } from './EntityNode'
import { LiveWire, Wire, type WireData } from './Wire'
import { canvasBridge, useInteraction, type PaletteItem } from './interaction'
import { summarize } from './summary'
import { QuickAdd } from './QuickAdd'

const nodeTypes = { entity: EntityNode }
const edgeTypes = { wire: Wire }
const SNAP_RADIUS = 64   // screen px: how far a port reaches out to catch the wire

interface PendingQuickAdd { at: { x: number; y: number }; screen: { x: number; y: number }; from: Entity; port: PortSpec | null }

export default function Canvas() {
  const deck = useDeck(s => s.deck)
  const commit = useDeck(s => s.commit)
  const select = useDeck(s => s.select)
  const selected = useDeck(s => s.selected)
  const layout = useDeck(s => s.layout)
  const setLayout = useDeck(s => s.setLayout)
  const moveNode = useDeck(s => s.moveNode)
  const specs = useSpecs(s => s.specs)
  const graph = useGraph()
  const flow = useReactFlow()
  const wrapper = useRef<HTMLDivElement>(null)
  const [quickAdd, setQuickAdd] = useState<PendingQuickAdd | null>(null)
  const [landed, setLanded] = useState<string | null>(null)
  const ix = useInteraction
  const runningStep = useInteraction(s => s.running.step)

  const detail = useDeck(s => s.detail)
  const ports = useCallback((e: Entity) => portsWithRefs(e, specs[specKey(e.block, e.type, e.subType)] ?? undefined, graph.refs), [specs, graph.refs])
  const heights = useCallback(() => {
    const h: Record<string, number> = {}
    for (const e of graph.entities) {
      const mine = graph.refs.filter(r => r.from === e.id)
      const shown = ports(e).filter(p => detail === 'full' || p.required || mine.some(r => r.role === p.role))
      h[e.id] = nodeHeight(shown.filter(p => !p.write).length, shown.filter(p => p.write).length, !!summarize(e, graph.nodes.get(e.id)!))
    }
    return h
  }, [graph, ports, detail])

  // ---- positions: user-dragged first, automatic for anything new ------------------------------
  const positions = useMemo(() => {
    const missing = graph.entities.filter(e => !layout[e.id])
    if (!missing.length) return layout
    const auto = autoLayout(graph.entities, graph.refs, heights())
    if (!Object.keys(layout).length) return auto
    // new entities that were not dropped at a point: next to what they connect to, else the tray
    const out = { ...layout }
    for (const e of missing) out[e.id] = auto[e.id]
    return out
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [graph.entities, graph.refs, layout])
  useEffect(() => { if (positions !== layout) setLayout(positions) }, [positions, layout, setLayout])
  const sequence = useMemo(() => sequenceOf(deck), [deck])

  // ---- nodes and edges derived from the deck ----------------------------------------------------
  const [nodes, setNodes] = useState<Node<EntityData>[]>([])
  useEffect(() => {
    setNodes(prev => {
      const prevById = new Map(prev.map(n => [n.id, n]))
      return graph.entities.map(e => {
        const refs = graph.refs.filter(r => r.from === e.id)
        const into = graph.refs.filter(r => r.to === e.id)
        const data: EntityData = {
          entity: e, spec: specs[specKey(e.block, e.type, e.subType)] ?? undefined, refs,
          readers: into.filter(r => r.role !== 'Output' && r.role !== 'SolutionExport').length,
          writers: into.filter(r => r.role === 'Output' || r.role === 'SolutionExport').length,
          issues: graph.issuesOf(e.id), summary: summarize(e, graph.nodes.get(e.id)!),
          stepIndex: e.block === 'Steps' ? sequence.indexOf(e.name) : -1,
        }
        const old = prevById.get(e.id)
        return { ...(old ?? {}), id: e.id, type: 'entity', position: old?.dragging ? old.position : positions[e.id] ?? { x: 0, y: 0 }, data, selected: selected === e.id }
      })
    })
  }, [graph, specs, positions, selected, sequence])

  const cut = useCallback((refId: string) => commit(removeRef(useDeck.getState().deck, refId)), [commit])
  const feedback = useMemo(() => feedbackRefs(graph.entities, graph.refs), [graph.entities, graph.refs])
  const edges = useMemo<Edge<WireData>[]>(() => {
    const out: Edge<WireData>[] = []
    const h = heights()
    for (const r of graph.refs) {
      const fe = flowEdge(r)
      if (!fe) continue
      const write = r.role === 'Output' || r.role === 'SolutionExport'
      const [source, target] = fe
      const sourceEntity = graph.byId.get(source)
      out.push({
        id: r.id, source, target, type: 'wire',
        sourceHandle: write ? `port:${r.role}` : 'out',
        targetHandle: write ? 'in' : `port:${r.role}`,
        data: { role: r.implicit ? 'plot data' : r.role, fromBlock: sourceEntity?.block ?? 'Steps', implicit: r.implicit,
          feedback: feedback.has(r.id), loopDepth: Math.max(h[source] ?? 110, h[target] ?? 110) / 2 + 40,
          live: runningStep !== null && graph.byId.get(r.from)?.name === runningStep, onCut: () => cut(r.id) },
        selected: selected === r.id,
        deletable: !r.implicit,
      })
    }
    return out
  }, [graph, runningStep, cut, selected, feedback, heights])

  // ---- no overlaps: once React Flow has measured the real node sizes, slide any auto-placed node
  // that collides down below its neighbour. Nodes the user dragged stay exactly where they were put.
  const pinned = useRef(new Set<string>())
  const deckLoads = useDeck(s => s.loads)
  useEffect(() => { pinned.current = new Set() }, [deckLoads])
  const sizeKey = nodes.map(n => `${n.id}:${n.measured?.width ?? 0}x${n.measured?.height ?? 0}`).join('|')
  useEffect(() => {
    const size: Record<string, { w: number; h: number }> = {}
    for (const n of nodes) if (n.measured?.width && n.measured?.height) size[n.id] = { w: n.measured.width, h: n.measured.height }
    if (Object.keys(size).length < nodes.length) return   // wait until every node is measured
    const moved = resolveOverlaps(positions, size, pinned.current)
    if (Object.keys(moved).length) setLayout({ ...positions, ...moved })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sizeKey, positions])

  const onNodesChange = useCallback((changes: NodeChange<Node<EntityData>>[]) => {
    setNodes(ns => applyNodeChanges(changes, ns))
    for (const c of changes) {
      if (c.type === 'position' && c.dragging) pinned.current.add(c.id)
      if (c.type === 'position' && c.position && !c.dragging) moveNode(c.id, c.position)
      if (c.type === 'remove') {
        const e = graph.byId.get(c.id)
        if (e) commit(removeEntity(useDeck.getState().deck, e), null)
      }
    }
  }, [moveNode, graph.byId, commit])

  // ---- drawing wires, with magnetic snapping ---------------------------------------------------
  const startRef = useRef<{ entity: Entity; port: PortSpec | null } | null>(null)
  const onConnectStart = useCallback((_: unknown, params: OnConnectStartParams) => {
    const entity = params.nodeId ? graph.byId.get(params.nodeId) : undefined
    if (!entity) return
    const role = params.handleId?.startsWith('port:') ? params.handleId.slice(5) : null
    const port = role ? ports(entity).find(p => p.role === role) ?? null : null
    startRef.current = { entity, port }
    ix.getState().setConnecting({ fromEntity: entity.id, fromPort: role, accepts: port?.accepts ?? [], write: !!port?.write, fromBlock: entity.block })
  }, [graph.byId, ports, ix])

  // candidate handles the wire may land on, in screen space
  const candidates = useCallback(() => {
    const start = startRef.current
    if (!start) return []
    const out: { entity: Entity; handleId: string; x: number; y: number; label: string; wiring: ReturnType<typeof resolveWiring> }[] = []
    const zoomRect = wrapper.current?.getBoundingClientRect()
    if (!zoomRect) return out
    const vp = flow.getViewport()
    const toScreen = (x: number, y: number) => ({ x: x * vp.zoom + vp.x + zoomRect.left, y: y * vp.zoom + vp.y + zoomRect.top })
    for (const e of graph.entities) {
      if (e.id === start.entity.id) continue
      const internal = flow.getInternalNode(e.id) as InternalNode | undefined
      const bounds = internal?.internals.handleBounds
      if (!internal || !bounds) continue
      const pos = internal.internals.positionAbsolute
      for (const h of [...(bounds.source ?? []), ...(bounds.target ?? [])]) {
        if (!h.id) continue
        let wiring = null
        if (start.port) {
          // from a port: land on the other entity's socket (out for read ports, in for write ports)
          if (h.id === (start.port.write ? 'in' : 'out') && start.port.accepts.includes(e.block)) wiring = { from: start.entity, port: start.port, to: e }
        } else if (h.id.startsWith('port:')) {
          const port = ports(e).find(p => p.role === h.id!.slice(5))
          if (port && port.accepts.includes(start.entity.block)) wiring = { from: e, port, to: start.entity }
        } else if (h.id === 'in' || h.id === 'out') {
          // socket to socket: let the schema pick the port
          wiring = resolveWiring(start.entity, ports(start.entity), e, ports(e))
        }
        if (!wiring) continue
        const p = toScreen(pos.x + h.x + h.width / 2, pos.y + h.y + h.height / 2)
        const label = `${wiring.from.name} / ${wiring.port.role === 'distribution' ? 'variable' : wiring.port.role} = ${wiring.to.name}`
        out.push({ entity: e, handleId: h.id, x: p.x, y: p.y, label, wiring })
      }
    }
    return out
  }, [flow, graph.entities, ports])

  useEffect(() => {
    const onMove = (ev: PointerEvent) => {
      if (!startRef.current) return
      const cands = candidates()
      let best: (typeof cands)[number] | null = null
      let bestD = SNAP_RADIUS
      for (const c of cands) {
        const d = Math.hypot(c.x - ev.clientX, c.y - ev.clientY)
        if (d < bestD) { best = c; bestD = d }
      }
      // anywhere over a node counts as aiming at it: snap to its nearest fitting handle
      if (!best) {
        const over = (document.elementFromPoint(ev.clientX, ev.clientY) as HTMLElement | null)?.closest('.react-flow__node') as HTMLElement | null
        const id = over?.dataset.id
        if (id) {
          for (const c of cands.filter(k => k.entity.id === id)) {
            const d = Math.hypot(c.x - ev.clientX, c.y - ev.clientY)
            if (!best || d < bestD) { best = c; bestD = d }
          }
        }
      }
      const rect = wrapper.current!.getBoundingClientRect()
      const vp = flow.getViewport()
      ix.getState().setSnap(best ? {
        entityId: best.entity.id, handleId: best.handleId, label: best.label,
        x: (best.x - rect.left - vp.x) / vp.zoom, y: (best.y - rect.top - vp.y) / vp.zoom,
      } : null)
      snapRef.current = best?.wiring ?? null
    }
    window.addEventListener('pointermove', onMove)
    return () => window.removeEventListener('pointermove', onMove)
  }, [candidates, flow, ix])
  const snapRef = useRef<ReturnType<typeof resolveWiring>>(null)

  const onConnectEnd = useCallback((ev: MouseEvent | TouchEvent, state: FinalConnectionState) => {
    const start = startRef.current
    const wiring = snapRef.current
    startRef.current = null
    snapRef.current = null
    ix.getState().setConnecting(null)
    if (!start) return
    if (wiring) {
      commit(addRef(useDeck.getState().deck, wiring.from, wiring.port, wiring.to))
      return
    }
    // released over nothing: offer to create something that fits right here
    if (!state.toNode) {
      const pt = 'changedTouches' in ev ? ev.changedTouches[0] : ev
      setQuickAdd({ at: flow.screenToFlowPosition({ x: pt.clientX, y: pt.clientY }), screen: { x: pt.clientX, y: pt.clientY }, from: start.entity, port: start.port })
    }
  }, [commit, flow, ix])

  // ---- palette drops -----------------------------------------------------------------------------
  // nearest spot to a wanted position that does not overlap any node (with a gap for wires)
  const freeSpot = useCallback((want: { x: number; y: number }) => {
    const boxes = graph.entities.map(e => {
      const p = positions[e.id]
      const n = flow.getInternalNode(e.id)
      return p ? { x: p.x, y: p.y, w: n?.measured?.width ?? NODE_W, h: n?.measured?.height ?? 110 } : null
    }).filter((b): b is { x: number; y: number; w: number; h: number } => b !== null)
    const GAP = 28
    const clear = (x: number, y: number) => boxes.every(b => x + NODE_W + GAP <= b.x || x >= b.x + b.w + GAP || y + 90 + GAP <= b.y || y >= b.y + b.h + GAP)
    if (clear(want.x, want.y)) return want
    for (let r = 1; r < 30; r++) {
      for (const [dx, dy] of [[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [-1, 1], [1, -1], [-1, -1]]) {
        const x = want.x + dx * r * 40, y = want.y + dy * r * 40
        if (clear(x, y)) return { x, y }
      }
    }
    return want
  }, [graph.entities, positions, flow])

  const place = useCallback(async (item: PaletteItem, at: { x: number; y: number } | null, onto: string | null, link?: { from: Entity; port: PortSpec | null }) => {
    const before = useDeck.getState().deck
    // a deck section (RunInfo, TestInfo, a variable group) is not a canvas node: add or select it,
    // edit it in the inspector, see its XML in the preview
    if (SETTINGS_BLOCKS.includes(item.block)) {
      const { deck: next, node } = await newSection(before, item.block)
      if (next !== before) commit(next, node.id)
      else useDeck.getState().select(node.id)
      useDeck.getState().setAdded(node.id)
      return
    }
    const { deck: added, node } = await newEntity(before, item.block, item.type, item.subType)
    let next = added
    const created: Entity = { id: node.id, block: item.block, type: item.type, name: node.attrs.name, subType: item.subType }
    // wire it to the entity it was dropped on, or the one the quick-add came from
    const partner = onto ? graph.byId.get(onto) : link?.from
    if (partner) {
      useSpecs.getState().load(item.block, item.type, item.subType)
      const spec = await import('../lib/api').then(m => m.api.entity(item.block, item.type, item.subType).catch(() => undefined))
      const createdPorts = portsWithRefs(created, spec, [])
      const w = link?.port
        ? { from: link.from, port: link.port, to: created }
        : resolveWiring(partner, ports(partner), created, createdPorts)
      if (w) next = addRef(next, w.from, w.port, w.to)
    }
    // dropped onto an entity: land beside it on the side the data flows (readers to the right,
    // things it reads to the left), in the first free slot; else exactly where it was dropped
    let pos: { x: number; y: number }
    if (onto && partner) {
      const p = positions[partner.id] ?? { x: 0, y: 0 }
      const w = resolveWiring(partner, ports(partner), created, [])
      const right = !w || w.from.id !== partner.id || !!w.port.write
      const x = p.x + (right ? NODE_W + 110 : -(NODE_W + 110))
      const taken = (y: number) => Object.values(positions).some(q => Math.abs(q.x - x) < NODE_W && Math.abs(q.y - y) < 90)
      let y = p.y
      for (let k = 1; taken(y) && k < 40; k++) y = p.y + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 100
      pos = { x, y }
    } else if (at) {
      pos = freeSpot({ x: at.x - NODE_W / 2, y: at.y - 30 })
    } else {
      const c = partner ? { x: (positions[partner.id]?.x ?? 0) + NODE_W + 110, y: positions[partner.id]?.y ?? 0 } : canvasBridge.center?.() ?? { x: 80, y: 80 }
      pos = c
    }
    moveNode(node.id, pos)
    commit(next, node.id)
    // a node placed beside its partner may land off screen: glide the view just enough to show it
    requestAnimationFrame(() => {
      const r = wrapper.current?.getBoundingClientRect()
      if (!r) return
      const vp = flow.getViewport()
      const sx = pos.x * vp.zoom + vp.x, sy = pos.y * vp.zoom + vp.y
      const w = NODE_W * vp.zoom, h = 120 * vp.zoom, m = 48
      const dx = sx < m ? m - sx : sx + w > r.width - m ? r.width - m - (sx + w) : 0
      const dy = sy < m ? m - sy : sy + h > r.height - m ? r.height - m - (sy + h) : 0
      if (dx || dy) flow.setViewport({ x: vp.x + dx, y: vp.y + dy, zoom: vp.zoom }, { duration: 350 })
    })
    setLanded(node.id)
    useDeck.getState().setAdded(node.id)
    setTimeout(() => setLanded(l => (l === node.id ? null : l)), 700)
  }, [graph.byId, ports, positions, moveNode, commit, freeSpot, flow])

  useEffect(() => {
    canvasBridge.toFlow = p => flow.screenToFlowPosition(p)
    canvasBridge.zoom = () => flow.getZoom()
    canvasBridge.drop = (item, at, onto) => { void place(item, at, onto) }
    canvasBridge.center = () => {
      const r = wrapper.current?.getBoundingClientRect()
      return r ? flow.screenToFlowPosition({ x: r.left + r.width / 2, y: r.top + r.height / 2 }) : { x: 80, y: 80 }
    }
    return () => { canvasBridge.drop = null }
  }, [flow, place])

  // center on an entity when asked (from the issue list, search ...)
  const focus = useInteraction(s => s.focus)
  useEffect(() => {
    if (!focus) return
    const p = positions[focus]
    if (p) flow.setCenter(p.x + NODE_W / 2, p.y + 60, { zoom: Math.max(flow.getZoom(), 0.9), duration: 500 })
    ix.getState().setFocus(null)
  }, [focus, positions, flow, ix])

  // nodes added beside an anchor (companions, Create it) that land off screen: pan just enough to show
  // them with the anchor, zooming out only if they cannot fit (layout.revealViewport)
  const reveal = useInteraction(s => s.reveal)
  useEffect(() => {
    if (!reveal) return
    ix.getState().setReveal(null)
    // wait for the new nodes to render and be measured
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const r = wrapper.current?.getBoundingClientRect()
      if (!r) return
      const at = useDeck.getState().layout
      const rect = (id: string) => {
        const p = at[id]
        const m = flow.getInternalNode(id)?.measured
        return p ? { x: p.x, y: p.y, w: m?.width ?? NODE_W, h: m?.height ?? NODE_H } : null
      }
      const added = reveal.ids.map(rect).filter((x): x is NonNullable<typeof x> => !!x)
      const next = revealViewport(flow.getViewport(), r, reveal.anchor ? rect(reveal.anchor) : null, added)
      const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
      if (next) flow.setViewport(next, { duration: still ? 0 : 350 })
    }))
  }, [reveal, flow, ix])

  // a deck that was just opened is fitted to the view once; building never moves the camera
  const loads = useDeck(s => s.loads)
  const fitted = useRef(-1)
  useEffect(() => {
    if (fitted.current === loads || !graph.entities.length) return
    fitted.current = loads
    requestAnimationFrame(() => flow.fitView({ padding: 0.12, duration: 0, maxZoom: 1 }))
  }, [loads, graph.entities.length, flow])

  const relayout = () => {
    pinned.current = new Set()   // Tidy re-places everything, including nodes the user dragged
    // lay out with the real measured heights where known, so the first pass already leaves room
    const h = heights()
    for (const e of graph.entities) { const m = flow.getInternalNode(e.id)?.measured?.height; if (m) h[e.id] = m }
    setLayout(autoLayout(graph.entities, graph.refs, h))
    requestAnimationFrame(() => flow.fitView({ padding: 0.12, duration: 450, maxZoom: 1 }))
  }

  const dragging = useInteraction(s => s.dragging)
  const landing = useInteraction(s => s.landing)
  const dropNode = useInteraction(s => s.dropNode)

  return (
    <div ref={wrapper} className="relative h-full w-full" data-canvas>
      <ReactFlow
        nodes={landed ? nodes.map(n => (n.id === landed ? { ...n, data: { ...n.data, landed: true } } : n)) : nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onConnectStart={onConnectStart}
        onConnectEnd={onConnectEnd}
        isValidConnection={() => snapRef.current !== null}
        connectionLineComponent={LiveWire}
        connectionRadius={0}
        onNodeClick={(_, n) => select(n.id)}
        onEdgeClick={(_, e) => select(e.id)}
        onPaneClick={() => { select(null); setQuickAdd(null) }}
        onEdgesDelete={es => es.forEach(e => cut(e.id))}
        deleteKeyCode={['Backspace', 'Delete']}
        minZoom={0.2}
        maxZoom={2}
        nodeDragThreshold={3}
        autoPanOnConnect
        autoPanOnNodeDrag
        selectionOnDrag={false}
        panOnScroll
        zoomOnPinch
        proOptions={{ hideAttribution: true }}
      >
        <Background variant={BackgroundVariant.Dots} gap={22} size={1.4} color="var(--grid-dot)" />
        <MiniMap pannable zoomable position="bottom-right" nodeBorderRadius={6}
          nodeColor={n => look((n.data as EntityData).entity.block).hue} nodeStrokeWidth={0} maskColor="var(--paper)"
          style={{ width: 168, height: 112 }} />
      </ReactFlow>

      {/* landing marker while dragging a palette card over empty canvas */}
      <AnimatePresence>
        {dragging && landing && !dropNode && (
          <LandingMarker key="landing" item={dragging} at={landing} />
        )}
      </AnimatePresence>

      {graph.entities.length === 0 && <EmptyCanvas />}

      <XmlPreview />
      <CompanionHint />

      <div className="absolute left-3 bottom-3 flex items-center gap-1 rounded-m border border-line bg-panel p-1 shadow-2">
        <button className="icon-btn" onClick={() => flow.zoomOut({ duration: 200 })} aria-label="Zoom out"><Minus size={16} /></button>
        <button className="icon-btn" onClick={() => flow.zoomIn({ duration: 200 })} aria-label="Zoom in"><Plus size={16} /></button>
        <button className="icon-btn" onClick={() => flow.fitView({ padding: 0.12, duration: 400, maxZoom: 1 })} aria-label="Fit deck"><Maximize size={15} /></button>
        <span className="w-px h-5 bg-line mx-0.5" />
        <button className="btn-quiet h-8 px-2" onClick={relayout}><LayoutGrid size={15} aria-hidden />Tidy</button>
      </div>

      <AnimatePresence>
        {quickAdd && (
          <QuickAdd key="qa" screen={quickAdd.screen} from={quickAdd.from} port={quickAdd.port}
            onPick={item => { void place(item, quickAdd.at, null, { from: quickAdd.from, port: quickAdd.port }); setQuickAdd(null) }}
            onClose={() => setQuickAdd(null)} />
        )}
      </AnimatePresence>
    </div>
  )
}

function LandingMarker({ item, at }: { item: PaletteItem; at: { x: number; y: number } }) {
  const { getViewport } = useReactFlow()
  const vp = getViewport()
  const l = look(item.block)
  return (
    <motion.div className="pointer-events-none absolute rounded-m border-2 border-dashed"
      style={{ left: at.x * vp.zoom + vp.x - (NODE_W / 2) * vp.zoom, top: at.y * vp.zoom + vp.y - 30 * vp.zoom, width: NODE_W * vp.zoom, height: 64 * vp.zoom, borderColor: l.hue, background: `color-mix(in srgb, ${l.hue} 7%, transparent)` }}
      initial={{ opacity: 0, scale: 0.85 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.9, transition: { duration: 0.12 } }}
      transition={{ type: 'spring', stiffness: 600, damping: 36 }} />
  )
}

function EmptyCanvas() {
  return (
    <div className="pointer-events-none absolute inset-0 grid place-items-center">
      <div className="text-center max-w-sm">
        <Sparkles className="mx-auto mb-3 text-cher" size={22} aria-hidden />
        <p className="text-md font-semibold text-ink" style={{ fontStretch: '92%' }}>Drag a model onto the canvas to start</p>
        <p className="mt-1 text-sm text-ink-2">Drop entities onto each other and RAVEN Studio wires them for you. Or start from a complete study, or open one of RAVEN's guide examples from the deck menu.</p>
        <button className="btn-line pointer-events-auto mt-4" onClick={() => useDeck.getState().setWorkflowsOpen(true)}>
          <Wand2 size={14} className="text-cher" aria-hidden />Start from a workflow
        </button>
      </div>
    </div>
  )
}

// One RAVEN entity on the canvas: an instrument module with a block-colored rail.
//   left edge   read ports: what it reads (a Step's Input/Model/Sampler, a Sampler's distributions)
//               plus one "in" socket where things it is written to plug in (a PointSet a Step outputs to)
//   right edge  write ports (a Step's Output, SolutionExport) plus one "out" socket where anything
//               that reads this entity plugs in
// So wires always run left to right, the way data moves through a run.
import { memo, useMemo } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'
import { motion } from 'motion/react'
import { AlertTriangle, CircleCheck, Loader, X } from 'lucide-react'
import { look } from '../lib/blocks'
import { portsWithRefs, type Entity, type PortSpec, type Ref } from '../lib/graph'
import type { Issue } from '../lib/issues'
import type { NodeSpec } from '../lib/types'
import { useInteraction } from './interaction'
import { useDeck } from '../lib/store'
import { discardableId, discardJustAdded } from '../lib/discard'

export interface EntityData extends Record<string, unknown> {
  entity: Entity
  spec?: NodeSpec
  refs: Ref[]            // references this entity makes
  readers: number        // entities that read this one
  writers: number        // steps that write into this one
  issues: Issue[]
  summary: string
  stepIndex: number
  landed?: boolean       // just dropped: spring in from the ghost and send a ring out
}

export const PORT_H = 22
export const HEAD_H = 52

// Height a node will render at, for layout before it has been measured.
export function nodeHeight(read: number, write: number, hasSummary: boolean) {
  return HEAD_H + (hasSummary ? 20 : 0) + (read + write ? (read + write) * PORT_H + 9 + (read && write ? 9 : 0) : 0) + 2
}
const SPRING = 'transform 200ms cubic-bezier(.3,1.7,.5,1), background 160ms, border-color 160ms, box-shadow 160ms'

function useWireState(entity: Entity) {
  const connecting = useInteraction(s => s.connecting)
  const snap = useInteraction(s => s.snap)
  return { connecting, snap, isSource: connecting?.fromEntity === entity.id }
}

function Port({ port, refs, entity, side }: { port: PortSpec; refs: Ref[]; entity: Entity; side: 'left' | 'right' }) {
  const { connecting, snap, isSource } = useWireState(entity)
  const wired = refs.filter(r => r.role === port.role)
  const handleId = `port:${port.role}`
  // a wire drawn from another entity's socket: this port lights up if it takes that block
  const ready = !!connecting && !isSource && connecting.fromPort === null && port.accepts.includes(connecting.fromBlock)
  const own = isSource && connecting?.fromPort === port.role
  const dim = !!connecting && !ready && !own
  const snapped = snap?.entityId === entity.id && snap.handleId === handleId
  const hue = look(port.accepts[0] ?? entity.block).hue
  const missing = port.required && !wired.length
  const left = side === 'left'
  return (
    <div className={`relative flex items-center gap-1 h-[22px] text-2xs ${left ? 'pl-3.5 pr-2' : 'pr-3.5 pl-2 flex-row-reverse'}`}
      style={{ opacity: dim ? 0.32 : 1, transition: 'opacity 160ms ease-out' }}>
      <Handle
        id={handleId}
        type={left ? 'target' : 'source'}
        position={left ? Position.Left : Position.Right}
        isConnectableStart
        isConnectableEnd
        className={`port-hit ${ready ? 'port-ready' : ''}`}
        style={{
          width: 11, height: 11, borderWidth: 2, borderRadius: 999, [left ? 'left' : 'right']: -6, top: '50%',
          ['--port' as string]: hue,
          background: wired.length || snapped ? hue : 'var(--panel)',
          borderColor: snapped ? 'var(--cherenkov)' : missing ? 'var(--warn)' : hue,
          transform: `translateY(-50%) scale(${snapped ? 1.5 : ready || own ? 1.22 : 1})`,
          transition: SPRING,
        }}
        aria-label={`${port.role} of ${entity.name}`}
      />
      <span className={`font-medium whitespace-nowrap ${missing ? 'text-warn' : 'text-ink-2'}`}>
        {port.role === 'distribution' ? 'distributions' : port.role}
        {port.required && <span className="text-warn" aria-label="required">*</span>}
      </span>
      <span className={`truncate font-code text-[11px] text-ink-3 min-w-0 ${left ? 'ml-auto text-right' : 'mr-auto'}`}>
        {wired.length > 2 ? `${wired.length} linked` : wired.map(r => r.targetName).join(', ')}
      </span>
    </div>
  )
}

function Socket({ entity, kind, active }: { entity: Entity; kind: 'in' | 'out'; active: number }) {
  const { connecting, snap, isSource } = useWireState(entity)
  const l = look(entity.block)
  const handleId = kind
  // out socket: target for a read port being drawn; in socket: target for a write port being drawn
  const ready = !!connecting && !isSource && connecting.fromPort !== null
    && connecting.accepts.includes(entity.block) && (kind === 'out') === !connecting.write
  const snapped = snap?.entityId === entity.id && snap.handleId === handleId
  const out = kind === 'out'
  return (
    <Handle
      id={handleId}
      type={out ? 'source' : 'target'}
      position={out ? Position.Right : Position.Left}
      isConnectableStart
      isConnectableEnd
      className={`port-hit ${ready ? 'port-ready' : ''}`}
      style={{
        width: 13, height: 13, borderWidth: 2, borderRadius: 999, top: HEAD_H / 2 + 1, [out ? 'right' : 'left']: -7,
        ['--port' as string]: l.hue,
        background: active || snapped ? l.hue : 'var(--panel)',
        borderColor: snapped ? 'var(--cherenkov)' : l.hue,
        transform: `translateY(-50%) scale(${snapped ? 1.5 : ready ? 1.25 : 1})`,
        opacity: kind === 'in' && !active && !ready && !snapped ? 0 : 1,
        // an invisible socket must not catch the pointer (it sits on the node's edge)
        pointerEvents: kind === 'in' && !active && !ready && !snapped ? 'none' : undefined,
        transition: SPRING + ', opacity 160ms',
      }}
      aria-label={out ? `connect from ${entity.name}` : `write into ${entity.name}`}
    />
  )
}

function EntityNodeView({ data, selected, dragging }: NodeProps & { data: EntityData }) {
  const { entity, spec, refs, issues, summary, stepIndex, readers, writers, landed } = data
  const l = look(entity.block)
  const Icon = l.icon
  const ports = useMemo(() => portsWithRefs(entity, spec, refs), [entity, spec, refs])
  const connecting = useInteraction(s => s.connecting)
  const dropNode = useInteraction(s => s.dropNode)
  const runningStep = useInteraction(s => s.running.step)
  const detail = useDeck(s => s.detail)
  const canDiscard = useDeck(s => discardableId(s) === entity.id)
  const isSource = connecting?.fromEntity === entity.id
  const acceptsIt = !!connecting && !isSource && (
    connecting.fromPort !== null ? connecting.accepts.includes(entity.block) : ports.some(p => p.accepts.includes(connecting.fromBlock)))
  const dimmed = !!connecting && !isSource && !acceptsIt
  const dropTarget = dropNode?.entityId === entity.id
  const errors = issues.filter(i => i.kind === 'error' || i.kind === 'dangling').length
  const todo = issues.length - errors
  const running = runningStep !== null && entity.block === 'Steps' && entity.name === runningStep
  const visible = (p: PortSpec) => detail === 'full' || p.required || refs.some(r => r.role === p.role)
  const readPorts = ports.filter(p => !p.write && visible(p))
  const writePorts = ports.filter(p => p.write && visible(p))
  const rows = readPorts.length + writePorts.length

  return (
    <motion.div
      className="relative rounded-m bg-panel"
      style={{ width: 232 }}
      initial={landed ? { scale: 1.08, opacity: 0.6, y: -6 } : false}
      animate={{
        scale: dragging ? 1.035 : dropTarget ? 1.025 : 1,
        rotate: dragging ? -0.7 : 0,
        y: 0,
        opacity: dimmed ? 0.38 : 1,
        boxShadow: dragging ? 'var(--shadow-lift)'
          : selected ? '0 0 0 2px var(--cherenkov), var(--shadow-2)'
          : acceptsIt || dropTarget ? `0 0 0 2px ${l.hue}, 0 0 28px -4px var(--cherenkov-glow)`
          : running ? '0 0 0 2px var(--cherenkov), 0 0 32px -6px var(--cherenkov-glow)'
          : 'var(--shadow-1)',
      }}
      transition={{ type: 'spring', stiffness: 520, damping: 34, mass: 0.7 }}
    >
      {landed && (
        <motion.div className="pointer-events-none absolute inset-0 rounded-m" style={{ border: `2px solid ${l.hue}` }}
          initial={{ opacity: 0.7, scale: 1 }} animate={{ opacity: 0, scale: 1.18 }} transition={{ duration: 0.55, ease: [0.2, 0.7, 0.3, 1] }} />
      )}
      {canDiscard && (
        <button className="nodrag nopan absolute -top-2.5 -right-2.5 z-10 w-6 h-6 rounded-full border border-line bg-panel shadow-2 flex items-center justify-center text-ink-2 hover:text-bad hover:border-bad cursor-pointer"
          onPointerDown={e => e.stopPropagation()} onClick={e => { e.stopPropagation(); discardJustAdded() }}
          aria-label={`Remove ${entity.name}, added by mistake`} title="Added by mistake? Remove it (Cmd Z brings it back)">
          <X size={13} aria-hidden />
        </button>
      )}
      <div className="absolute left-0 top-0 bottom-0 w-[3px] rounded-l-m" style={{ background: l.hue }} />
      <div className="border border-line rounded-m">
        <div className="flex items-start gap-2.5 pl-3.5 pr-2.5 pt-2.5 pb-1.5" style={{ minHeight: HEAD_H }}>
          <span className="mt-0.5 grid place-items-center w-7 h-7 rounded-s shrink-0"
            style={{ background: `color-mix(in srgb, ${l.hue} 14%, transparent)`, color: l.hue }}>
            <Icon size={15} strokeWidth={2.1} aria-hidden />
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5">
              <span className="font-code text-[13px] font-medium text-ink truncate" title={entity.name}>
                {entity.name || <span className="text-warn">unnamed</span>}
              </span>
              {stepIndex >= 0 && (
                <span className="chip bg-sunk text-ink-2 font-code" title={`Step ${stepIndex + 1} of the run sequence`}>{stepIndex + 1}</span>
              )}
            </div>
            <div className="text-2xs text-ink-2 truncate" style={{ fontStretch: '88%' }}>
              {entity.type}{entity.subType && entity.subType !== entity.type ? <> / <span className="text-ink">{entity.subType}</span></> : null}
            </div>
          </div>
          <div className="flex items-center gap-1 pt-0.5">
            {running && <Loader size={14} className="animate-spin text-cher" aria-label="running" />}
            {errors > 0 ? (
              <span className="chip bg-bad-soft text-bad" title={issues.map(i => i.message).join('\n')}><AlertTriangle size={11} aria-hidden />{issues.length}</span>
            ) : todo > 0 ? (
              <span className="chip bg-warn-soft text-warn" title={issues.map(i => i.message).join('\n')}>{todo} to fill</span>
            ) : spec ? (
              <CircleCheck size={14} className="text-ok" aria-label="complete" />
            ) : null}
          </div>
        </div>
        {summary && (
          <div className="pl-3.5 pr-2.5 pb-2 font-code text-[11px] text-ink-3 truncate" title={summary}>{summary}</div>
        )}
        {rows > 0 && (
          <div className="border-t border-line bg-panel-2 py-1 rounded-b-m">
            {readPorts.map(p => <Port key={p.role} port={p} refs={refs} entity={entity} side="left" />)}
            {readPorts.length > 0 && writePorts.length > 0 && <div className="h-px bg-line mx-3 my-1" />}
            {writePorts.map(p => <Port key={p.role} port={p} refs={refs} entity={entity} side="right" />)}
          </div>
        )}
      </div>
      {entity.block !== 'Steps' && <Socket entity={entity} kind="in" active={writers} />}
      <Socket entity={entity} kind="out" active={readers} />
    </motion.div>
  )
}

export const EntityNode = memo(EntityNodeView)

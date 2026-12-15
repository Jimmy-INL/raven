// Wires: references between entities. Tinted by the block of the entity the data comes from, so
// a glance tells you what flows where. Hovering shows the role; selecting reveals a cut button.
import { memo, useEffect, useRef, useState } from 'react'
import { BaseEdge, EdgeLabelRenderer, getBezierPath, type ConnectionLineComponentProps, type EdgeProps } from '@xyflow/react'
import { Scissors } from 'lucide-react'
import { look } from '../lib/blocks'
import { useInteraction } from './interaction'

export interface WireData extends Record<string, unknown> {
  role: string
  fromBlock: string     // block of the entity the data comes from (colors the wire)
  live: boolean         // part of the running step
  dangling?: boolean
  implicit?: boolean
  feedback?: boolean    // closes a loop in the data flow (drawn as a loop back, dashed)
  loopDepth?: number    // how far below the nodes a backward wire runs, to clear them
  onCut: () => void
}

// A wire whose target sits left of its source (a feedback loop, e.g. a sampler reading back the data its
// step writes) would curl through both nodes as a bezier. Route it as a loop instead: out of the source to
// the right, down past the lower of the two nodes, back left, and into the target port from the left.
function loopPath(sx: number, sy: number, tx: number, ty: number, below: number) {
  const r = 14, out = 26
  const xr = sx + out, xl = tx - out
  const yb = Math.max(sy, ty) + below
  return {
    path: `M ${sx} ${sy} H ${xr - r} Q ${xr} ${sy} ${xr} ${sy + r} V ${yb - r} Q ${xr} ${yb} ${xr - r} ${yb}`
      + ` H ${xl + r} Q ${xl} ${yb} ${xl} ${yb - r} V ${ty + r} Q ${xl} ${ty} ${xl + r} ${ty} H ${tx}`,
    labelX: (xr + xl) / 2, labelY: yb,
  }
}

function WireView({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data, selected }: EdgeProps & { data: WireData }) {
  const [hover, setHover] = useState(false)
  const connecting = useInteraction(s => s.connecting)
  const backward = targetX < sourceX + 40
  const [bPath, bx, by] = getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, curvature: 0.32 })
  const loop = backward ? loopPath(sourceX, sourceY, targetX, targetY, data.loopDepth ?? 90) : null
  const path = loop?.path ?? bPath
  const labelX = loop?.labelX ?? bx
  const labelY = loop?.labelY ?? by
  const hue = look(data.fromBlock).hue
  const emphasis = selected || hover
  // a wire made while the app is open draws itself in from its source
  const born = useRef(performance.now())
  const fresh = born.current - mountedAt > 1500
  const [drawn, setDrawn] = useState(!fresh)
  useEffect(() => { if (!drawn) requestAnimationFrame(() => requestAnimationFrame(() => setDrawn(true))) }, [drawn])
  return (
    <>
      <BaseEdge id={`${id}-halo`} path={path} style={{ stroke: 'var(--cherenkov-glow)', strokeWidth: emphasis ? 8 : 0, opacity: emphasis ? 0.5 : 0, filter: 'blur(3px)' }} />
      <BaseEdge
        id={id}
        path={path}
        interactionWidth={18}
        className={data.live ? 'wire-live' : ''}
        pathLength={fresh && !data.live && !data.implicit && !data.dangling ? 1 : undefined}
        style={{
          ...(fresh && !data.live && !data.implicit && !data.dangling
            ? { strokeDasharray: 1, strokeDashoffset: drawn ? 0 : 1, transition: 'stroke-dashoffset 420ms cubic-bezier(.2,.8,.2,1), stroke 160ms, stroke-width 160ms' } : {}),
          stroke: selected ? 'var(--cherenkov)' : hue,
          strokeWidth: emphasis ? 2.4 : 1.6,
          opacity: connecting ? 0.25 : 0.9,
          strokeDasharray: data.live ? undefined : data.dangling ? '3 4' : data.implicit ? '1 4' : data.feedback ? '6 4' : undefined,
          strokeLinecap: data.implicit ? 'round' : undefined,
        }}
      />
      {/* invisible fat path for hover */}
      <path d={path} fill="none" stroke="transparent" strokeWidth={18} onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)} />
      <EdgeLabelRenderer>
        {(emphasis) && (
          <div className="nodrag nopan absolute flex items-center gap-1 pointer-events-auto"
            style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}
            onMouseEnter={() => setHover(true)} onMouseLeave={() => setHover(false)}>
            <span className="chip bg-panel border border-line text-ink-2 shadow-1 font-code" title={data.feedback ? 'Feedback: this reads back data an earlier wire produces' : undefined}>
              {data.role}{data.feedback ? ' (feedback)' : ''}
            </span>
            {selected && !data.implicit && (
              <button className="grid place-items-center w-6 h-6 rounded-full bg-panel border border-line text-bad shadow-1 hover:bg-bad-soft cursor-pointer"
                onClick={data.onCut} aria-label={`Disconnect ${data.role}`} title="Disconnect (Delete)">
                <Scissors size={12} aria-hidden />
              </button>
            )}
          </div>
        )}
      </EdgeLabelRenderer>
    </>
  )
}

const mountedAt = performance.now()
export const Wire = memo(WireView)

// The wire under the cursor while connecting: springs to the snapped port, glows, flows.
export function LiveWire({ fromX, fromY, toX, toY, fromPosition, toPosition }: ConnectionLineComponentProps) {
  const snap = useInteraction(s => s.snap)
  const tx = snap ? snap.x : toX
  const ty = snap ? snap.y : toY
  const [path] = getBezierPath({ sourceX: fromX, sourceY: fromY, targetX: tx, targetY: ty, sourcePosition: fromPosition, targetPosition: toPosition, curvature: 0.32 })
  return (
    <g>
      <path d={path} fill="none" stroke="var(--cherenkov-glow)" strokeWidth={7} style={{ filter: 'blur(4px)' }} />
      <path d={path} fill="none" stroke="var(--cherenkov)" strokeWidth={2.2} className="wire-live" />
      <circle cx={tx} cy={ty} r={snap ? 7 : 4} fill={snap ? 'var(--cherenkov)' : 'var(--panel)'} stroke="var(--cherenkov)" strokeWidth={2}
        style={{ transition: 'r 160ms cubic-bezier(.3,1.6,.5,1)' }} />
      {snap && (
        <foreignObject x={tx + 12} y={ty - 13} width={220} height={26} style={{ overflow: 'visible' }}>
          <div className="inline-flex chip bg-cher text-on-cher shadow-2 font-code">{snap.label}</div>
        </foreignObject>
      )}
    </g>
  )
}

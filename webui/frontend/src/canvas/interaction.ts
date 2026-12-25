// Transient interaction state for the canvas, kept out of the deck store so pointer moves never
// re-render the whole app: a wire being drawn, and a palette item being dragged in.
import { create } from 'zustand'

export interface PaletteItem { block: string; type: string; subType?: string }

// A wire being drawn starts at either a port (Step.Model) or an entity itself (the projectile model).
export interface Connecting {
  fromEntity: string
  fromPort: string | null      // role when started on a port, null when started on the entity
  accepts: string[]            // blocks a port accepts (port start)
  write: boolean               // started on a write port (a Step Output): lands on an entity's "in" socket
  fromBlock: string            // block of the entity it started on
}

export interface Snap { entityId: string; handleId: string; x: number; y: number; label: string }

interface InteractionState {
  connecting: Connecting | null
  snap: Snap | null            // where the wire would attach if released now
  dragging: PaletteItem | null
  pointer: { x: number; y: number }
  dropNode: { entityId: string; label: string } | null   // node under a palette drag that it would connect to
  overCanvas: boolean
  landing: { x: number; y: number } | null                 // flow position the dragged item would land at
  running: { step: string | null; runId: string | null }
  focus: string | null         // entity to center the canvas on
  reveal: { anchor: string | null; ids: string[] } | null   // nodes just added beside an anchor: pan them into view
  setConnecting: (c: Connecting | null) => void
  setSnap: (s: Snap | null) => void
  setDragging: (d: PaletteItem | null) => void
  setPointer: (p: { x: number; y: number }) => void
  setDropNode: (d: { entityId: string; label: string } | null) => void
  setOverCanvas: (v: boolean, landing?: { x: number; y: number } | null) => void
  setRunning: (r: { step: string | null; runId: string | null }) => void
  setFocus: (id: string | null) => void
  setReveal: (r: { anchor: string | null; ids: string[] } | null) => void
}

export const useInteraction = create<InteractionState>(set => ({
  connecting: null,
  snap: null,
  dragging: null,
  pointer: { x: 0, y: 0 },
  dropNode: null,
  overCanvas: false,
  landing: null,
  running: { step: null, runId: null },
  focus: null,
  reveal: null,
  setConnecting: connecting => set({ connecting, snap: null }),
  setSnap: snap => set({ snap }),
  setDragging: dragging => set({ dragging, dropNode: null, overCanvas: false, landing: null }),
  setPointer: pointer => set({ pointer }),
  setDropNode: dropNode => set({ dropNode }),
  setOverCanvas: (overCanvas, landing = null) => set({ overCanvas, landing }),
  setRunning: running => set({ running }),
  setFocus: focus => set({ focus }),
  setReveal: reveal => set({ reveal }),
}))

// The canvas registers how to turn screen coordinates into flow coordinates, and how to drop.
export const canvasBridge: {
  toFlow: ((p: { x: number; y: number }) => { x: number; y: number }) | null
  zoom: () => number
  drop: ((item: PaletteItem, at: { x: number; y: number } | null, onto: string | null) => void) | null
  center: (() => { x: number; y: number }) | null
} = { toFlow: null, zoom: () => 1, drop: null, center: null }

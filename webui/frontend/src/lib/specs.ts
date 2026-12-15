// Entity specs from the schema service, cached so canvas nodes can read them synchronously after
// the first fetch (no flicker when the deck re-renders).
import { useEffect } from 'react'
import { create } from 'zustand'
import { api } from './api'
import type { BlockSummary, DeckNode, NodeSpec } from './types'

interface SpecState {
  specs: Record<string, NodeSpec | null>   // null = requested, not arrived (or no spec)
  blocks: Record<string, BlockSummary> | null
  runInfo: NodeSpec | null
  sections: Record<string, NodeSpec>       // RunInfo, TestInfo, VariableGroups
  load: (block: string, type: string, subType?: string) => void
  loadBlocks: () => void
}

export const specKey = (block: string, type: string, subType?: string) => `${block}/${type}/${subType ?? ''}`

export const useSpecs = create<SpecState>((set, get) => ({
  specs: {},
  blocks: null,
  runInfo: null,
  sections: {},
  load: (block, type, subType) => {
    const key = specKey(block, type, subType)
    if (key in get().specs) return
    set(s => ({ specs: { ...s.specs, [key]: null } }))
    api.entity(block, type, subType)
      .then(spec => set(s => ({ specs: { ...s.specs, [key]: spec } })))
      .catch(() => {
        // an unknown subType still has the entity's own spec
        if (subType) api.entity(block, type).then(spec => set(s => ({ specs: { ...s.specs, [key]: spec } }))).catch(() => {})
      })
  },
  loadBlocks: () => {
    if (get().blocks) return
    api.blocks().then(blocks => set({ blocks })).catch(() => {})
    for (const b of ['RunInfo', 'TestInfo', 'VariableGroups']) {
      api.blockSpec(b).then(spec => set(s => ({ sections: { ...s.sections, [b]: spec }, ...(b === 'RunInfo' ? { runInfo: spec } : {}) }))).catch(() => {})
    }
  },
}))

export function useEntitySpec(block?: string, type?: string, subType?: string): NodeSpec | undefined {
  const key = block && type ? specKey(block, type, subType) : ''
  const spec = useSpecs(s => (key ? s.specs[key] : undefined))
  const load = useSpecs(s => s.load)
  useEffect(() => { if (block && type) load(block, type, subType) }, [block, type, subType, load])
  return spec ?? undefined
}

export const getSpec = (block: string, type: string, subType?: string) => useSpecs.getState().specs[specKey(block, type, subType)] ?? undefined

// Walk from an entity's spec down to the spec of one of its descendants.
export function specAlong(spec: NodeSpec | undefined, trail: DeckNode[]): NodeSpec | undefined {
  let s = spec
  for (const n of trail) {
    s = s?.children.find(c => c.name === n.tag)
    if (!s) return undefined
  }
  return s
}

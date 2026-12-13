import type { BlockSummary, NodeSpec, ValidationResult } from './types'

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}
async function post<T>(url: string, body: unknown): Promise<T> {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}

export interface Example { id: string; title: string; section: string; description: string; blocks: string[]; entities: number }
export interface RunSummary { id: string; name: string; status: 'queued' | 'running' | 'done' | 'failed' | 'stopped'; returncode: number | null; started: number; elapsed: number; deck: string; ignoreVersions?: boolean }

const specCache = new Map<string, Promise<NodeSpec>>()
let blocksCache: Promise<Record<string, BlockSummary>> | null = null

export const api = {
  blocks: () => (blocksCache ??= get<Record<string, BlockSummary>>('/api/schema/blocks')),
  entity: (block: string, entity: string, subType?: string) => {
    const key = `${block}/${entity}/${subType ?? ''}`
    if (!specCache.has(key)) {
      const q = subType ? `?subType=${encodeURIComponent(subType)}` : ''
      const p = get<NodeSpec>(`/api/schema/entity/${block}/${entity}${q}`)
      p.catch(() => specCache.delete(key))
      specCache.set(key, p)
    }
    return specCache.get(key)!
  },
  blockSpec: (block: string) => get<NodeSpec>(`/api/schema/block/${block}`),
  validate: (xml: string, workingDir?: string | null) => post<ValidationResult>('/api/deck/validate', { xml, workingDir: workingDir ?? null }),
  examples: () => get<Example[]>('/api/examples'),
  example: (id: string) => get<{ xml: string; dir: string; name: string }>(`/api/examples/${id}`),
  startRun: (xml: string, name: string, workingDir?: string | null, ignoreVersions = false) =>
    post<RunSummary>('/api/runs', { xml, name, workingDir: workingDir ?? null, ignoreVersions }),
  runs: () => get<RunSummary[]>('/api/runs'),
  run: (id: string, offset: number) => get<{ run: RunSummary; log: { text: string; offset: number } }>(`/api/runs/${id}?offset=${offset}`),
  stopRun: (id: string) => post<{ stopped: boolean }>(`/api/runs/${id}/stop`, {}),
}

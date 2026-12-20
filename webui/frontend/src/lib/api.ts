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
// RAVEN's workflow templates (ravenframework/InputTemplates/Workflows): a gallery card and its form
export type WorkflowFieldKind = 'model' | 'data' | 'variables' | 'bounds' | 'constants' | 'names' | 'int' | 'float' | 'text' | 'bool' | 'choice'
export interface WorkflowField {
  name: string; label: string; kind: WorkflowFieldKind; default: unknown; help: string; required: boolean
  choices?: { value: string; label: string }[]; min?: number; max?: number; distributions?: string[]; source?: string
  /** bounds fields: false hides the starting value (e.g. a genetic algorithm has none) */
  start?: boolean
}
export interface WorkflowInfo {
  id: string; title: string; category: string; summary: string; description: string; steps: string[]
  fields: WorkflowField[]; distributions: Record<string, { name: string; label: string; default: number }[]>
}
export interface WorkflowModel { file: string; inputs: string[]; outputs: string[] }
export interface WorkflowData { file: string; columns: string[] }
export interface WorkflowBuilt { xml: string; name: string; dir: string | null; validation: ValidationResult; warnings: string[] }
export type WorkflowResult = { ok: true; built: WorkflowBuilt } | { ok: false; field: string | null; message: string }
export interface EnvCheck {
  ok: boolean
  state: 'ok' | 'outdated' | 'missing' | 'error'
  env: string
  python: string
  pythonVersion: string
  missing: { lib: string; need: string }[]
  wrong: { lib: string; need: string; found: string }[]
  error: string | null
  seconds: number
  checkedAt: number
  fix: string
  fixCommand?: string
}
// a plugin's input explorer (backend/pluginhooks.py): parts of a drawing, each linked to the input text
export type Span = [number, number, number]          // 1-based line, first char, end char
export interface ExplorerCell { id: string; r?: number; c?: number; key: string; text?: string; group?: string; tip?: string; also?: string[]; orbit?: string; wedge?: boolean }
export interface ExplorerLegend { key: string; label: string }
export interface GridView {
  id: string; title: string; kind: 'grid'; rows: number; cols: number
  symmetry?: 'full' | 'half' | 'quarter' | 'mirror4' | 'octant'; note?: string
  colLabels: ({ text: string; id: string } | null)[]; rowLabels: ({ text: string; id: string } | null)[]
  layers: { id: string; title: string; cells: ExplorerCell[]; legend: ExplorerLegend[]; palette?: 'categorical' }[]
}
export interface StackView {
  id: string; title: string; kind: 'stack'; unit: string
  planes: { id: string; height: number; tip: string }[]
  columns: { id: string; title: string; subtitle: string; tag: string; cells: ExplorerCell[]; facts: string[] }[]
  legend: ExplorerLegend[]
}
// a view the plugin draws itself: SVG markup whose parts carry data-part (link id), data-group (lit together),
// data-tip (hover text) and data-show (click switches to that layer); Studio hosts and links it
export interface SvgView {
  id: string; title: string; kind: 'svg'; note?: string
  layers: { id: string; title: string; svg: string; legend?: { label: string; swatch: string }[] }[]
  legend?: { label: string; swatch: string }[]
}
// a walkthrough step: what to light up, which view layer to show, and why
export interface ExplorerStep { title: string; caption: string; ids: string[]; view?: string; layer?: string; lines?: [number, number] }
export interface Explorer {
  plugin: string; title: string; subtitle: string
  summary: { label: string; value: string; id: string }[]
  views: (GridView | StackView | SvgView)[]
  steps?: ExplorerStep[]
  text?: string           // the text the spans refer to, when the plugin expands the file (a deck with includes inlined)
  issues: { level: 'ok' | 'warning' | 'error'; message: string; ids: string[] }[]
  spans: Record<string, Span[]>
}
export interface RunOptions { ignoreVersions?: boolean; interfaceCheck?: boolean }
export interface RunSummary { id: string; name: string; status: 'queued' | 'running' | 'done' | 'failed' | 'stopped'; returncode: number | null; started: number; elapsed: number; deck: string; ignoreVersions?: boolean; interfaceCheck?: boolean }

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
  workflows: () => get<WorkflowInfo[]>('/api/workflows'),
  workflowModels: (dir: string) => get<WorkflowModel[]>(`/api/workflows/models?dir=${encodeURIComponent(dir)}`),
  workflowData: (dir: string) => get<WorkflowData[]>(`/api/workflows/data?dir=${encodeURIComponent(dir)}`),
  // a wrong answer comes back as {field, message} (HTTP 422), so the form can mark the field
  buildWorkflow: async (id: string, answers: Record<string, unknown>, dir: string | null): Promise<WorkflowResult> => {
    const r = await fetch(`/api/workflows/${encodeURIComponent(id)}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ answers, dir }) })
    const body = await r.json().catch(() => ({}))
    if (r.ok) return { ok: true, built: body as WorkflowBuilt }
    const detail = body?.detail
    if (detail && typeof detail === 'object') return { ok: false, field: detail.field ?? null, message: detail.message ?? String(detail) }
    return { ok: false, field: null, message: typeof detail === 'string' ? detail : `${r.status} ${r.statusText}` }
  },
  env: (refresh = false) => get<EnvCheck>(`/api/env${refresh ? '?refresh=true' : ''}`),
  explore: (name: string, text: string) => post<{ explorer: Explorer | null }>('/api/explore', { name, text }),
  locateDeck: (name: string, xml: string) => post<{ needsFolder: boolean; folders: string[] }>('/api/decks/locate', { name, xml }),
  deckDirs: (path = '') => get<{ path: string; parent: string | null; dirs: { name: string; path: string; decks: number }[] }>(`/api/decks/dirs?path=${encodeURIComponent(path)}`),
  example: (id: string) => get<{ xml: string; dir: string; name: string }>(`/api/examples/${id}`),
  startRun: (xml: string, name: string, workingDir: string | null, options: RunOptions = {}) =>
    post<RunSummary>('/api/runs', { xml, name, workingDir, ignoreVersions: !!options.ignoreVersions, interfaceCheck: !!options.interfaceCheck }),
  runs: () => get<RunSummary[]>('/api/runs'),
  run: (id: string, offset: number) => get<{ run: RunSummary; log: { text: string; offset: number } }>(`/api/runs/${id}?offset=${offset}`),
  stopRun: (id: string) => post<{ stopped: boolean }>(`/api/runs/${id}/stop`, {}),
  outputs: (id: string) => get<RunOutputs>(`/api/runs/${id}/outputs`),
  fileUrl: (id: string, path: string) => `/api/runs/${id}/file/${path.split('/').map(encodeURIComponent).join('/')}`,
}

export interface OutputFile { path: string; name: string; kind: 'image' | 'pdf' | 'html' | 'table' | 'text'; size: number; modified: number }
export interface RunOutputs { folder: string | null; files: OutputFile[]; total?: number }

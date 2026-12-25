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
// companion graph (backend/companions.py): what usually goes with an entity, mined from RAVEN's decks
export interface CompanionEntity { block: string; type: string; subType?: string | null }
export interface CompanionKind { block: string; type: string; subType: string | null }
export interface CompanionSuggestion extends CompanionKind {
  /** uses: the anchor references it; usedBy: it references the anchor; cooccurs: same deck, no direct link */
  relation: 'uses' | 'usedBy' | 'cooccurs'
  /** the referencing tag (Step role Input/Model/Output/Sampler, distribution, source ...); for cooccurs, the
   *  role it most often plays in a Step that also wires the anchor */
  port: string | null
  share: number           // decks / of, in (0, 1]: this type exactly
  decks: number           // mined decks with the anchor and this link (or this type)
  roleShare: number       // roleDecks / of: any type in this role (any distribution it uses)
  roleDecks: number       // mined decks with the anchor and any type in this role
  of: number              // mined decks with the anchor
  examples: string[]      // up to 3 repo-relative deck paths, user-guide decks first
  alternatives: (CompanionKind & { share: number; decks: number })[]   // other types seen in the same role
  templates: string[]     // workflow template ids that have the same link
  via: { step: string; anchorRole: string; role: string; share: number } | null
  lift: number | null     // cooccurs only: share / base rate of the type over all mined decks
}
export interface CompanionTemplateMatch {
  id: string; title: string
  score: number           // matched / total entity types of the template build
  matched: number; total: number
  missing: CompanionKind[]
  prefill: Record<string, string>   // choice answers of the matching build (e.g. {sampling: 'LHS'})
}
// real-deck snippets (backend/snippets.py): filled-in blocks cut from RAVEN's user-guide and test decks
export interface SnippetRef { role: string; name: string; block: string; type: string; subType: string | null }
export interface SnippetBlock { block: string; type: string; subType: string | null; name: string; xml: string }
export interface Snippet extends SnippetBlock {
  id: number
  deck: string            // repo-relative source deck
  label: 'guide' | 'test'
  description: string     // first sentence of the deck's TestInfo description, else its file name
  refs: SnippetRef[]      // the names it references (they may be missing from the user's deck)
  uses?: SnippetBlock[]   // what it references in its own deck, and what those reference
  size: number; complete: number; rare: number
}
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
  companions: (block: string, type: string, subType?: string | null, entities?: CompanionEntity[], limit?: number) => {
    const q = new URLSearchParams({ block, type })
    if (subType) q.set('subType', subType)
    if (entities?.length) q.set('entities', JSON.stringify(entities.map(e => ({ block: e.block, type: e.type, subType: e.subType ?? null }))))
    if (limit !== undefined) q.set('limit', String(limit))
    return get<CompanionSuggestion[]>(`/api/companions?${q}`)
  },
  companionTemplates: (entities: CompanionEntity[]) =>
    get<CompanionTemplateMatch[]>(`/api/companions/templates?entities=${encodeURIComponent(JSON.stringify(
      entities.map(e => ({ block: e.block, type: e.type, subType: e.subType ?? null }))))}`),
  snippets: (block: string, type: string, subType?: string | null) => {
    const q = new URLSearchParams({ block, type })
    if (subType) q.set('subType', subType)
    return get<Snippet[]>(`/api/snippets?${q}`)
  },
  snippetCounts: () => get<Record<string, number>>('/api/snippets/counts'),
  env:(refresh = false) => get<EnvCheck>(`/api/env${refresh ? '?refresh=true' : ''}`),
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
  // a large printed CSV, thinned on the server to at most maxRows evenly strided rows
  csvSample: (id: string, path: string, maxRows: number) =>
    get<CsvSample>(`/api/runs/${id}/csv/${path.split('/').map(encodeURIComponent).join('/')}?maxRows=${maxRows}`),
  // any run folder (Results view): read-only, nothing outside the folder
  resultRuns: (limit = 60) => get<{ runs: ResultRun[] }>(`/api/results/runs?limit=${limit}`),
  resultDirs: (path = '') => get<ResultDirs>(`/api/results/dirs?path=${encodeURIComponent(path)}`),
  resultFiles: (folder: string) => get<FolderOutputs>(`/api/results/files?run=${encodeURIComponent(folder)}`),
  resultFileUrl: (folder: string, path: string) => `/api/results/file?root=${encodeURIComponent(folder)}&path=${encodeURIComponent(path)}`,
  resultCsv: (folder: string, path: string, maxRows: number) =>
    get<CsvSample>(`/api/results/csv?run=${encodeURIComponent(folder)}&path=${encodeURIComponent(path)}&maxRows=${maxRows}`),
}

export interface OutputFile { path: string; name: string; kind: 'image' | 'pdf' | 'html' | 'table' | 'text'; size: number; modified: number }
export interface RunOutputs { folder: string | null; files: OutputFile[]; total?: number; truncated?: boolean }
/** a run folder's files; exists is false (and files empty) when RAVEN has not written the folder yet */
export interface FolderOutputs extends RunOutputs { exists: boolean; modified: number | null; deck: string | null; deckDir: string | null; runId: string | null }
export interface CsvSample { columns: string[]; rows: string[][]; total: number; step: number }
export interface ResultRun { name: string; path: string; deck: string | null; figures: number; modified: number; studio: string | null }
export interface ResultDirs { path: string; parent: string | null; figures: number; dirs: { name: string; path: string; figures: number }[] }

/** a file URL with its modification time, so a re-run shows the new file, not the browser's copy */
export const stamped = (url: string, modified: number) => `${url}${url.includes('?') ? '&' : '?'}t=${Math.round(modified)}`

/** where the Data files list reads from: a Studio run (only what it wrote) or any folder */
export interface OutputSource {
  key: string
  live: boolean                 // still being written: poll
  list: () => Promise<RunOutputs>
  fileUrl: (path: string) => string
  csvSample: (path: string, maxRows: number) => Promise<CsvSample>
}
export const runOutputs = (run: RunSummary): OutputSource => ({
  key: `run:${run.id}`, live: run.status === 'running' || run.status === 'queued',
  list: () => api.outputs(run.id), fileUrl: p => api.fileUrl(run.id, p), csvSample: (p, n) => api.csvSample(run.id, p, n),
})
export const folderOutputs = (folder: string): OutputSource => ({
  key: `dir:${folder}`, live: false,
  list: () => api.resultFiles(folder), fileUrl: p => api.resultFileUrl(folder, p), csvSample: (p, n) => api.resultCsv(folder, p, n),
})

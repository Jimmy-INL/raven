// The Results view's state: which run folder it shows, how it got there, and the per-deck memory of
// the last folder viewed. Looking at results never changes the deck.
import { create } from 'zustand'
import type { DeckNode } from './types'

/** how the shown folder was chosen */
export type ResultsSource = 'run' | 'deck' | 'recent' | 'browse' | 'link' | 'dashboard'
export interface ResultsShown {
  folder: string
  source: ResultsSource
  runId?: string | null        // a Studio run of this session: Data files then shows only what it wrote
  runName?: string | null
  finished?: number | null     // epoch seconds, when known
}
/** what the backend says about a folder (GET /api/results/files) */
export interface FolderInfo { deck: string | null; deckDir: string | null; modified: number | null }
export interface OpenDeck { deckName: string; deckDir: string | null; workingDir: string | null }
export type ResultsTab = 'plots' | 'data'

// ---- paths (posix; the server runs on macOS / Linux) ----

export function normalizePath(p: string): string {
  const abs = p.startsWith('/')
  const out: string[] = []
  for (const part of p.split('/')) {
    if (!part || part === '.') continue
    if (part === '..') { if (out.length && out[out.length - 1] !== '..') out.pop(); else if (!abs) out.push('..') }
    else out.push(part)
  }
  return (abs ? '/' : '') + out.join('/')
}
export const joinPath = (base: string, rel: string) => normalizePath(rel.startsWith('/') ? rel : `${base}/${rel}`)
export const samePath = (a: string | null | undefined, b: string | null | undefined) => !!a && !!b && normalizePath(a) === normalizePath(b)
export const baseName = (p: string) => normalizePath(p).split('/').pop() ?? p

/** <RunInfo><WorkingDir> of a deck, resolved against the deck's folder (null when the folder is unknown) */
export function deckWorkingDir(deck: DeckNode, deckDir: string | null): string | null {
  if (!deckDir) return null
  const info = deck.children.find(c => c.tag === 'RunInfo')
  const wd = info?.children.find(c => c.tag === 'WorkingDir')?.text.trim() ?? ''
  return wd ? joinPath(deckDir, wd) : normalizePath(deckDir)
}

// ---- the ?run= deep link ----

export function runParam(search: string): string | null {
  const v = new URLSearchParams(search).get('run')
  return v ? v : null
}
/** the query string with run= set (or removed), every other parameter (e2e, ...) kept */
export function searchWithRun(search: string, folder: string | null): string {
  const q = new URLSearchParams(search)
  if (folder) q.set('run', folder); else q.delete('run')
  const s = q.toString()
  return s ? `?${s}` : ''
}

// ---- which run is shown, said plainly ----

const HOW: Record<ResultsSource, string> = {
  run: 'This Studio run', deck: "This deck's last run", recent: 'A recent run', browse: 'Browsed folder',
  link: 'Opened from a link', dashboard: 'Picked in the dashboard',
}
export interface ShownLabel { how: string; writer: string | null; mismatch: string | null }
export function describeShown(shown: ResultsShown, info: FolderInfo | null, open: OpenDeck): ShownLabel {
  const how = shown.source === 'run' && shown.runName ? `${HOW.run} (${shown.runName})` : HOW[shown.source]
  const writer = info?.deck ?? null
  let mismatch: string | null = null
  if (writer) {
    const same = info?.deckDir && open.deckDir
      ? samePath(joinPath(info.deckDir, writer), joinPath(open.deckDir, open.deckName))
      : baseName(writer) === baseName(open.deckName)
    if (!same) mismatch = `Showing results of ${writer}, not the open deck (${open.deckName}).`
  } else if (open.workingDir && !samePath(shown.folder, open.workingDir)) {
    mismatch = `This is not the folder ${open.deckName} writes to.`
  }
  return { how, writer, mismatch }
}

/** recent runs matching a filter (name, path or deck; every word must match) */
export function filterRuns<T extends { name: string; path: string; deck?: string | null }>(runs: T[], query: string): T[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return runs
  return runs.filter(r => { const hay = `${r.name} ${r.path} ${r.deck ?? ''}`.toLowerCase(); return words.every(w => hay.includes(w)) })
}

// ---- per-deck memory (localStorage; private mode just forgets) ----

type KV = Pick<Storage, 'getItem' | 'setItem'>
const memoryKey = (deckName: string) => `studio.results.${deckName}`
const browserStorage = (): KV | null => { try { return typeof localStorage === 'undefined' ? null : localStorage } catch { return null } }
export function remember(deckName: string, shown: ResultsShown, kv: KV | null = browserStorage()) {
  try { kv?.setItem(memoryKey(deckName), JSON.stringify(shown)) } catch { /* private mode */ }
}
/** the folder last viewed while this deck was open; a run id is dropped (it may be from an earlier server) */
export function recall(deckName: string, kv: KV | null = browserStorage()): ResultsShown | null {
  try {
    const v = JSON.parse(kv?.getItem(memoryKey(deckName)) ?? 'null')
    if (!v || typeof v.folder !== 'string' || !(v.source in HOW)) return null
    return { folder: v.folder, source: v.source, runName: v.runName ?? null, finished: v.finished ?? null, runId: null }
  } catch { return null }
}

// ---- store ----

interface ResultsState {
  shown: ResultsShown | null
  forDeck: string | null       // the deck open when it was chosen (another deck recalls its own)
  frame: string | null         // folder the dashboard iframe was opened on (it may move on by itself)
  tab: ResultsTab
  notice: { text: string; action: 'log' | 'results' } | null
  open: (shown: ResultsShown | null, deckName: string, opts?: { keepFrame?: boolean; tab?: ResultsTab }) => void
  setTab: (tab: ResultsTab) => void
  setNotice: (n: ResultsState['notice']) => void
}

export const useResults = create<ResultsState>(set => ({
  shown: null,
  forDeck: null,
  frame: null,
  tab: 'plots',
  notice: null,
  open: (shown, deckName, opts) => {
    if (shown) remember(deckName, shown)
    set(s => ({ shown, forDeck: deckName, frame: opts?.keepFrame ? s.frame : shown?.folder ?? null, ...(opts?.tab ? { tab: opts.tab } : {}) }))
  },
  setTab: tab => set({ tab }),
  setNotice: notice => set({ notice }),
}))

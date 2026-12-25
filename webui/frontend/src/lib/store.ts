// One deck store shared by every mode, with undo/redo over whole-deck snapshots (decks are small
// trees and updates are structural-shared, so snapshots are cheap).
import { create } from 'zustand'
import type { DeckNode, ValidationResult } from './types'
import { emptyDeck, updateNode } from './deck'

export type Mode = 'canvas' | 'outline' | 'xml' | 'run' | 'results' | 'explore'
export type Detail = 'full' | 'essentials' | 'guided'
export type Theme = 'light' | 'dark'

interface Layout { [entityId: string]: { x: number; y: number } }

interface DeckState {
  deck: DeckNode
  deckName: string
  deckDir: string | null        // folder relative paths resolve against (set when opened from an example/disk)
  loads: number                 // bumps each time a whole deck is opened (the canvas fits it to view)
  selected: string | null       // DeckNode id
  mode: Mode
  detail: Detail
  theme: Theme
  validation: ValidationResult | null
  layout: Layout                // canvas positions by entity id
  past: DeckNode[]
  future: DeckNode[]
  paletteOpen: boolean
  commandOpen: boolean
  setDeck: (deck: DeckNode, meta?: { name?: string; dir?: string | null }) => void
  setDeckDir: (dir: string | null) => void
  needsFolder: boolean          // the deck refers to files by relative path, so it must run from its own folder
  setNeedsFolder: (v: boolean) => void
  workflowsOpen: boolean        // the workflow gallery (deck menu or empty canvas)
  setWorkflowsOpen: (v: boolean) => void
  folderAsk: (() => void) | null  // a run waiting for the deck's folder; called once one is chosen
  setFolderAsk: (f: (() => void) | null) => void
  inputFile: { name: string; text: string } | null   // a plugin input opened in the Explore view (not a RAVEN deck)
  interfaceCheck: boolean      // run RAVEN with its interfaceCheck flag (codes write inputs but are not executed)
  added: { id: string; at: number; depth: number; ids?: string[]; withUses?: boolean } | null
                                // the node a palette drop just created (the XML preview opens on it); depth = undo
                                // history length right after the add; ids = every entity that add created (an
                                // insert with what it uses), all taken back together; withUses = it brought its companions
  setAdded: (id: string | null, more?: { ids?: string[]; withUses?: boolean }) => void
  setInterfaceCheck: (v: boolean) => void
  setInputFile: (f: { name: string; text: string } | null) => void
  commit: (next: DeckNode, select?: string | null) => void
  update: (id: string, fn: (n: DeckNode) => DeckNode) => void
  undo: () => void
  redo: () => void
  select: (id: string | null) => void
  setMode: (mode: Mode) => void
  setDetail: (detail: Detail) => void
  setTheme: (theme: Theme) => void
  setValidation: (v: ValidationResult | null) => void
  setLayout: (layout: Layout) => void
  moveNode: (id: string, pos: { x: number; y: number }) => void
  setPaletteOpen: (open: boolean) => void
  setCommandOpen: (open: boolean) => void
}

const HISTORY = 200
const stored = <T extends string>(key: string, fallback: T): T => {
  try { return (localStorage.getItem(key) as T) || fallback } catch { return fallback }
}
const store = (key: string, value: string) => { try { localStorage.setItem(key, value) } catch { /* private mode */ } }
const systemTheme = (): Theme => (typeof matchMedia !== 'undefined' && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')

export const useDeck = create<DeckState>((set, get) => ({
  deck: emptyDeck(),
  deckName: 'untitled.xml',
  deckDir: null,
  needsFolder: false,
  workflowsOpen: false,
  folderAsk: null,
  loads: 0,
  selected: null,
  mode: 'canvas',
  detail: stored<Detail>('studio.detail', 'full'),
  theme: stored<Theme>('studio.theme', systemTheme()),
  validation: null,
  layout: {},
  past: [],
  future: [],
  paletteOpen: true,
  commandOpen: false,
  setDeck: (deck, meta) => set(s => ({
    deck, selected: null, validation: null, layout: {}, past: [...s.past, s.deck].slice(-HISTORY), future: [], loads: s.loads + 1,
    deckName: meta?.name ?? s.deckName, deckDir: meta?.dir !== undefined ? meta.dir : s.deckDir,
  })),
  setDeckDir: deckDir => set({ deckDir }),
  setNeedsFolder: needsFolder => set({ needsFolder }),
  setWorkflowsOpen: workflowsOpen => set({ workflowsOpen }),
  setFolderAsk: folderAsk => set({ folderAsk }),
  inputFile: null,
  added: null,
  setAdded: (id, more) => set({ added: id ? { id, at: Date.now(), depth: get().past.length, ...more } : null }),
  interfaceCheck: stored<'1' | '0'>('studio.interfaceCheck', '0') === '1',
  setInterfaceCheck: interfaceCheck => { store('studio.interfaceCheck', interfaceCheck ? '1' : '0'); set({ interfaceCheck }) },
  setInputFile: inputFile => set({ inputFile }),
  commit: (next, select) => {
    const s = get()
    if (next === s.deck) return
    set({ deck: next, past: [...s.past, s.deck].slice(-HISTORY), future: [], validation: null,
      ...(select !== undefined ? { selected: select } : {}) })
  },
  update: (id, fn) => get().commit(updateNode(get().deck, id, fn)),
  undo: () => set(s => s.past.length
    ? { deck: s.past[s.past.length - 1], past: s.past.slice(0, -1), future: [s.deck, ...s.future], validation: null }
    : {}),
  redo: () => set(s => s.future.length
    ? { deck: s.future[0], future: s.future.slice(1), past: [...s.past, s.deck], validation: null }
    : {}),
  select: selected => set({ selected }),
  setMode: mode => set({ mode }),
  setDetail: detail => { store('studio.detail', detail); set({ detail }) },
  setTheme: theme => { store('studio.theme', theme); set({ theme }) },
  setValidation: validation => set({ validation }),
  setLayout: layout => set({ layout }),
  moveNode: (id, pos) => set(s => ({ layout: { ...s.layout, [id]: pos } })),
  setPaletteOpen: paletteOpen => set({ paletteOpen }),
  setCommandOpen: commandOpen => set({ commandOpen }),
}))

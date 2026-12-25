// Top bar: deck menu, mode switcher (a sliding indicator, not four buttons), detail level, undo,
// next blank, validate and run.
import { useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import {
  BarChart3, BookOpen, ChevronDown, CodeXml, FilePlus2, FolderOpen, GraduationCap, Layers, ListTree, Moon, Network, Play, Redo2, Save,
  ShieldCheck, SquareTerminal, Sun, TextCursorInput, Undo2, Loader, ScanSearch, Wand2,
} from 'lucide-react'
import { useDeck, type Detail, type Mode } from '../lib/store'
import { emptyDeck, parseXML, toXML } from '../lib/deck'
import { api } from '../lib/api'
import { useGraph } from '../lib/useGraph'
import { useSpecs, specKey } from '../lib/specs'
import { blanksOfDeck, stepBlank, type DeckBlank } from '../lib/blanks'
import { useInteraction } from '../canvas/interaction'
import type { NodeSpec } from '../lib/types'
import Examples from './Examples'
import Workflows from './Workflows'
import DeckFolder, { useLocateOnOpen } from './DeckFolder'
import EnvStatus from './EnvStatus'

const MODES: { id: Mode; label: string; icon: typeof Network; key: string }[] = [
  { id: 'canvas', label: 'Canvas', icon: Network, key: '1' },
  { id: 'outline', label: 'Outline', icon: ListTree, key: '2' },
  { id: 'xml', label: 'XML', icon: CodeXml, key: '3' },
  { id: 'run', label: 'Run', icon: SquareTerminal, key: '4' },
  { id: 'results', label: 'Results', icon: BarChart3, key: '5' },
]
// shown only while a plugin input file is open (see modes/ExploreMode.tsx)
const EXPLORE = { id: 'explore' as Mode, label: 'Explore', icon: ScanSearch, key: '6' }
const DETAILS: { id: Detail; label: string; icon: typeof Layers; hint: string }[] = [
  { id: 'full', label: 'Full', icon: Layers, hint: 'Every setting RAVEN accepts' },
  { id: 'essentials', label: 'Essentials', icon: ListTree, hint: 'Required and already-set settings' },
  { id: 'guided', label: 'Guided', icon: GraduationCap, hint: 'Essentials with RAVEN’s explanation under each field' },
]

export default function TopBar({ onRun, running }: { onRun: () => void; running: boolean }) {
  const folderAsk = useDeck(s => s.folderAsk)
  const mode = useDeck(s => s.mode)
  const setMode = useDeck(s => s.setMode)
  const theme = useDeck(s => s.theme)
  const setTheme = useDeck(s => s.setTheme)
  const undo = useDeck(s => s.undo)
  const redo = useDeck(s => s.redo)
  const canUndo = useDeck(s => s.past.length > 0)
  const canRedo = useDeck(s => s.future.length > 0)
  const deckName = useDeck(s => s.deckName)
  const inputFile = useDeck(s => s.inputFile)
  const interfaceCheck = useDeck(s => s.interfaceCheck)
  const [validating, setValidating] = useState(false)
  const graph = useGraph()
  const validate = async () => {
    setValidating(true)
    const { deck, deckDir, setValidation } = useDeck.getState()
    try { setValidation(await api.validate(toXML(deck), deckDir)) } finally { setValidating(false) }
  }
  const validation = useDeck(s => s.validation)
  const open = graph.issues.length
  return (
    <header className="flex items-center gap-2 h-12 px-3 border-b border-line bg-panel shrink-0">
      <Brand />
      <DeckMenu name={deckName} />
      <div className="w-px h-6 bg-line mx-1" />
      <nav className="relative flex items-center h-8 p-0.5 rounded-m bg-sunk" aria-label="View">
        {(inputFile ? [...MODES, EXPLORE] : MODES).map(m => (
          <button key={m.id} onClick={() => setMode(m.id)} aria-pressed={mode === m.id} title={`${m.label} (${m.key})`}
            className={`relative z-10 flex items-center gap-1.5 h-7 px-2.5 rounded-s text-sm font-medium cursor-pointer transition-colors duration-150 ${mode === m.id ? 'text-ink' : 'text-ink-2 hover:text-ink'}`}>
            {mode === m.id && <motion.span layoutId="mode-pill" className="absolute inset-0 -z-10 rounded-s bg-panel shadow-1" transition={{ type: 'spring', stiffness: 600, damping: 40 }} />}
            <m.icon size={14} aria-hidden />{m.label}
          </button>
        ))}
      </nav>
      <DetailSwitch />
      <div className="ml-auto flex items-center gap-1">
        <button className="icon-btn" onClick={undo} disabled={!canUndo} aria-label="Undo" title="Undo (Cmd Z)"><Undo2 size={16} /></button>
        <button className="icon-btn" onClick={redo} disabled={!canRedo} aria-label="Redo" title="Redo (Cmd Shift Z)"><Redo2 size={16} /></button>
        <button className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
        </button>
        <div className="w-px h-6 bg-line mx-1" />
        <NextBlank />
        <button className="btn-line" onClick={validate} disabled={validating} title="Check the deck with RAVEN's own input specs">
          {validating ? <Loader size={14} className="animate-spin" aria-hidden /> : <ShieldCheck size={14} className={validation?.ok ? 'text-ok' : ''} aria-hidden />}
          {validation ? (validation.ok ? 'Valid' : `${validation.errors.length} error${validation.errors.length === 1 ? '' : 's'}`) : 'Validate'}
        </button>
        <EnvStatus />
        <button className="btn-primary" data-action="run" onClick={onRun} disabled={running}
          title={open ? `${open} things still to finish` : interfaceCheck ? "Run RAVEN's interfaceCheck: code inputs are written, the codes are not run" : 'Run the deck with RAVEN'}>
          {running ? <Loader size={14} className="animate-spin" aria-hidden /> : <Play size={14} aria-hidden />}{running ? 'Running' : interfaceCheck ? 'Check' : 'Run'}
        </button>
      </div>
      <AnimatePresence>{folderAsk && <DeckFolder suggestions={[]} onClose={() => {
        const resume = useDeck.getState().folderAsk
        useDeck.getState().setFolderAsk(null)
        if (useDeck.getState().deckDir) resume?.()
      }} />}</AnimatePresence>
    </header>
  )
}

// ---- Next blank: walk every required field still empty, deck-wide (F8, Shift F8 back) -------------
const specsNow = (specs: ReturnType<typeof useSpecs.getState>['specs'], sections: Record<string, NodeSpec>) => ({
  section: (tag: string) => sections[tag],
  entity: (block: string, type: string, subType?: string) => specs[specKey(block, type, subType)] ?? specs[specKey(block, type)] ?? undefined,
})

function useDeckBlanks(): DeckBlank[] {
  const deck = useDeck(s => s.deck)
  const specs = useSpecs(s => s.specs)
  const sections = useSpecs(s => s.sections)
  return useMemo(() => blanksOfDeck(deck, specsNow(specs, sections)), [deck, specs, sections])
}

let lastBlank: { key: string; index: number; entityId: string; loads: number } | null = null

// Select the blank's entity, show it (the canvas centres on it), then focus its field in the
// inspector once the inspector has rendered it (fields carry data-field, see Inspector.tsx).
export function stepToBlank(dir: 1 | -1) {
  const st = useDeck.getState()
  const { specs, sections } = useSpecs.getState()
  const blanks = blanksOfDeck(st.deck, specsNow(specs, sections))
  // a newly opened deck starts from its first blank
  const i = stepBlank(blanks, lastBlank?.loads === st.loads ? lastBlank : null, dir, st.selected)
  if (i < 0) return
  const b = blanks[i]
  lastBlank = { key: b.key, index: i, entityId: b.entityId, loads: st.loads }
  if (st.mode !== 'canvas' && st.mode !== 'outline') st.setMode('canvas')
  st.select(b.entityId)
  useInteraction.getState().setFocus(b.entityId)
  const sel = b.kind === 'attribute' ? `${b.nodeId}@${b.name}` : b.kind === 'child' ? `${b.nodeId}/${b.name}` : b.nodeId
  let tries = 0
  const find = () => {
    const el = document.querySelector<HTMLElement>(`[data-field="${CSS.escape(sel)}"]`)
    if (!el) { if (++tries < 60) requestAnimationFrame(find); return }
    // the field's own control, not the info or remove buttons beside its label
    const target = el.matches('input, select, textarea, button') ? el
      : el.querySelector<HTMLElement>('input, select, textarea') ?? el.querySelector<HTMLElement>('button[role="switch"]')
    el.scrollIntoView({ block: 'center', behavior: 'smooth' })
    target?.focus({ preventScroll: true })
  }
  requestAnimationFrame(find)
}

function NextBlank() {
  const blanks = useDeckBlanks()
  const n = blanks.length
  return (
    <button className="btn-line" onClick={() => stepToBlank(1)} disabled={!n} data-action="next-blank"
      title={n ? 'Go to the next required field still empty (F8; Shift F8 for the previous one)' : 'No required fields left empty'}>
      <TextCursorInput size={14} aria-hidden />Next blank
      <span className={`chip ${n ? 'bg-warn-soft text-warn' : 'bg-sunk text-ink-3'}`} aria-label={`${n} blank${n === 1 ? '' : 's'} left`}>{n}</span>
    </button>
  )
}

function Brand() {
  const [about, setAbout] = useState(false)
  return (
    <>
      <button className="flex items-center gap-2 pl-1 pr-2 h-9 rounded-s select-none hover:bg-sunk cursor-pointer shrink-0 whitespace-nowrap" onClick={() => setAbout(true)} aria-label="About RAVEN Studio">
        {/* RAVEN's own raven (doc/misc/RAVEN_Logo.png, as on the VS Code extension), tinted with the theme's ink */}
        <span aria-hidden className="block w-[30px] h-[23px] bg-ink" style={{ WebkitMaskImage: 'url(/brand/raven-mark-small.png)', maskImage: 'url(/brand/raven-mark-small.png)', WebkitMaskSize: 'contain', maskSize: 'contain', WebkitMaskRepeat: 'no-repeat', maskRepeat: 'no-repeat', WebkitMaskPosition: 'center', maskPosition: 'center' }} />
        <span className="text-sm font-semibold text-ink" style={{ fontStretch: '86%', letterSpacing: '-0.01em' }}>RAVEN Studio</span>
      </button>
      <AnimatePresence>
        {about && (
          <>
            <motion.div className="fixed inset-0 z-50 bg-ink/40" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setAbout(false)} />
            <div className="fixed inset-0 z-50 grid place-items-center p-4 pointer-events-none">
            <motion.div role="dialog" aria-label="About RAVEN Studio" className="pointer-events-auto w-[420px] max-w-full rounded-l border border-line bg-panel p-6 text-center shadow-lift"
              initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.98 }} transition={{ type: 'spring', stiffness: 520, damping: 38 }}>
              <span role="img" aria-label="RAVEN logo" className="block mx-auto w-[240px] h-[178px] bg-ink" style={{ WebkitMaskImage: 'url(/brand/raven-logo.png)', maskImage: 'url(/brand/raven-logo.png)', WebkitMaskSize: 'contain', maskSize: 'contain', WebkitMaskRepeat: 'no-repeat', maskRepeat: 'no-repeat', WebkitMaskPosition: 'center', maskPosition: 'center' }} />
              <h2 className="mt-3 text-[22px] font-medium tracking-[0.34em] text-ink-2 pl-[0.34em]">STUDIO</h2>
              <p className="mt-1 text-sm text-ink-2">Build, run and explore RAVEN decks visually. The deck is built from RAVEN's own input specs, so what you draw is what RAVEN reads.</p>
              <button className="btn-line mt-5" onClick={() => setAbout(false)}>Close</button>
            </motion.div>
            </div>
          </>
        )}
      </AnimatePresence>
    </>
  )
}

function DetailSwitch() {
  const detail = useDeck(s => s.detail)
  const setDetail = useDeck(s => s.setDetail)
  const [open, setOpen] = useState(false)
  const cur = DETAILS.find(d => d.id === detail)!
  return (
    <div className="relative">
      <button className="btn-quiet" onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="listbox" title="How much of each entity to show">
        <cur.icon size={14} aria-hidden />{cur.label}<ChevronDown size={13} className="text-ink-3" aria-hidden />
      </button>
      <AnimatePresence>
        {open && (
          <>
            <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
            <motion.ul role="listbox" className="absolute left-0 top-9 z-50 w-72 rounded-l border border-line bg-panel p-1 shadow-lift"
              initial={{ opacity: 0, y: -4, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -2, transition: { duration: 0.1 } }}
              transition={{ type: 'spring', stiffness: 640, damping: 40 }}>
              {DETAILS.map(d => (
                <li key={d.id} role="option" aria-selected={d.id === detail}>
                  <button className={`w-full flex items-start gap-2.5 px-2.5 py-2 rounded-s text-left cursor-pointer ${d.id === detail ? 'bg-cher-soft' : 'hover:bg-sunk'}`}
                    onClick={() => { setDetail(d.id); setOpen(false) }}>
                    <d.icon size={15} className={d.id === detail ? 'text-cher mt-0.5' : 'text-ink-2 mt-0.5'} aria-hidden />
                    <span><span className="block text-sm font-medium text-ink">{d.label}</span><span className="block text-xs text-ink-2">{d.hint}</span></span>
                  </button>
                </li>
              ))}
            </motion.ul>
          </>
        )}
      </AnimatePresence>
    </div>
  )
}

function DeckMenu({ name }: { name: string }) {
  const setDeck = useDeck(s => s.setDeck)
  const [open, setOpen] = useState(false)
  const [examples, setExamples] = useState(false)
  const workflowsOpen = useDeck(s => s.workflowsOpen)
  const [folderAsk, setFolderAsk] = useState<string[] | null>(null)
  const file = useRef<HTMLInputElement>(null)
  const locate = useLocateOnOpen()
  const openFile = async (f: File) => {
    let text: string
    try { text = await f.text() } catch (e) { alert(`Could not read ${f.name}: ${(e as Error).message}`); return }
    if (file.current) file.current.value = ''
    // a plugin's own input (geometry, layout...): show it in Explore; the deck is left as it is
    const explored = await api.explore(f.name, text).catch(() => ({ explorer: null }))
    if (explored.explorer) {
      useDeck.getState().setInputFile({ name: f.name, text })
      useDeck.getState().setMode('explore')
      return
    }
    try { setDeck(parseXML(text), { name: f.name, dir: null }) } catch (e) { alert(`${f.name} is not valid XML: ${(e as Error).message}`); return }
    // a picked file has no folder; one that loads files by relative path needs it to run
    const r = await locate(f.name, text)
    if (r.needsFolder && r.folders.length !== 1) setFolderAsk(r.folders)
    if (file.current) file.current.value = ''
  }
  const save = () => {
    const blob = new Blob([toXML(useDeck.getState().deck) + '\n'], { type: 'application/xml' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = name
    a.click()
  }
  const item = 'w-full flex items-center gap-2.5 px-2.5 h-8 rounded-s text-sm text-ink hover:bg-sunk cursor-pointer'
  return (
    <div className="relative min-w-0">
      <button className="btn-quiet font-code text-[13px] text-ink max-w-full" onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="menu" title={name}>
        <span className="truncate">{name}</span><ChevronDown size={13} className="text-ink-3 shrink-0" aria-hidden />
      </button>
      <input ref={file} type="file" accept=".xml,.yaml,.yml,.inp,.txt" hidden onChange={e => e.target.files?.[0] && openFile(e.target.files[0])} />
      <AnimatePresence>
        {open && (
          <>
            <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
            <motion.div role="menu" className="absolute left-0 top-9 z-50 w-56 rounded-l border border-line bg-panel p-1 shadow-lift"
              initial={{ opacity: 0, y: -4, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, transition: { duration: 0.1 } }}
              transition={{ type: 'spring', stiffness: 640, damping: 40 }}>
              <button role="menuitem" className={item} onClick={() => { setDeck(emptyDeck(), { name: 'untitled.xml', dir: null }); useDeck.getState().setNeedsFolder(false); setOpen(false) }}><FilePlus2 size={15} className="text-ink-2" aria-hidden />New deck</button>
              <button role="menuitem" className={item} onClick={() => { useDeck.getState().setWorkflowsOpen(true); setOpen(false) }}><Wand2 size={15} className="text-ink-2" aria-hidden />New from a workflow…</button>
              <button role="menuitem" className={item} onClick={() => { setExamples(true); setOpen(false) }}><BookOpen size={15} className="text-ink-2" aria-hidden />Open a guide example</button>
              <button role="menuitem" className={item} onClick={() => { file.current?.click(); setOpen(false) }}><FolderOpen size={15} className="text-ink-2" aria-hidden />Open file…</button>
              <div className="h-px bg-line my-1" />
              <button role="menuitem" className={item} onClick={() => { save(); setOpen(false) }}><Save size={15} className="text-ink-2" aria-hidden />Download XML</button>
            </motion.div>
          </>
        )}
      </AnimatePresence>
      <AnimatePresence>{examples && <Examples onClose={() => setExamples(false)} />}</AnimatePresence>
      <AnimatePresence>{workflowsOpen && <Workflows onClose={() => useDeck.getState().setWorkflowsOpen(false)} />}</AnimatePresence>
      <AnimatePresence>{folderAsk && <DeckFolder suggestions={folderAsk} onClose={() => setFolderAsk(null)} />}</AnimatePresence>
    </div>
  )
}

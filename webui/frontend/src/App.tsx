import { useEffect } from 'react'
import { ReactFlowProvider } from '@xyflow/react'
import { AnimatePresence, motion } from 'motion/react'
import { useDeck } from './lib/store'
import { useSpecs } from './lib/specs'
import TopBar, { stepToBlank } from './shell/TopBar'
import Palette from './shell/Palette'
import Inspector from './inspector/Inspector'
import Canvas from './canvas/Canvas'
import OutlineMode from './modes/OutlineMode'
import XmlMode from './modes/XmlMode'
import RunMode, { useRunner } from './modes/RunMode'
import ExploreMode from './modes/ExploreMode'
import ResultsMode, { ResultsNotice } from './modes/ResultsMode'
import { runParam, searchWithRun, useResults } from './lib/results'
import ErrorBoundary from './shell/ErrorBoundary'

function useShortcuts() {
  const undo = useDeck(s => s.undo)
  const redo = useDeck(s => s.redo)
  const setMode = useDeck(s => s.setMode)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null
      const typing = el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement || !!el?.closest?.('.cm-editor')
      const mod = e.metaKey || e.ctrlKey
      if (mod && e.key.toLowerCase() === 'z' && !typing) { e.preventDefault(); if (e.shiftKey) redo(); else undo() }
      if (mod && e.key.toLowerCase() === 'y' && !typing) { e.preventDefault(); redo() }
      if (!mod && !typing && ['1', '2', '3', '4'].includes(e.key)) setMode((['canvas', 'outline', 'xml', 'run'] as const)[Number(e.key) - 1])
      if (!mod && !typing && e.key === '5') setMode('results')
      if (!mod && !typing && e.key === '6' && useDeck.getState().inputFile) setMode('explore')
      if (e.key === 'Escape' && !typing) useDeck.getState().select(null)
      // next / previous blank; works while typing in a field (not in the XML editor)
      if (e.key === 'F8' && !mod && !el?.closest?.('.cm-editor')) { e.preventDefault(); stepToBlank(e.shiftKey ? -1 : 1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [undo, redo, setMode])
}

// ?run=<folder> opens Results on that folder; while Results is shown the URL names its folder (other
// parameters, such as e2e, are kept)
function useResultsLink() {
  const mode = useDeck(s => s.mode)
  const folder = useResults(s => s.shown?.folder ?? null)
  useEffect(() => {
    const asked = runParam(location.search)
    if (!asked) return
    useResults.getState().open({ folder: asked, source: 'link' }, useDeck.getState().deckName)
    useDeck.getState().setMode('results')
  }, [])
  useEffect(() => {
    const search = searchWithRun(location.search, mode === 'results' ? folder : null)
    if (search !== location.search) {
      try { history.replaceState(history.state, '', `${location.pathname}${search}${location.hash}`) } catch { /* sandboxed */ }
    }
  }, [mode, folder])
}

export default function App() {
  const mode = useDeck(s => s.mode)
  const setMode = useDeck(s => s.setMode)
  const theme = useDeck(s => s.theme)
  const loadBlocks = useSpecs(s => s.loadBlocks)
  const runner = useRunner()
  useShortcuts()
  useResultsLink()
  useEffect(() => { loadBlocks() }, [loadBlocks])
  useEffect(() => { document.documentElement.dataset.theme = theme }, [theme])
  const building = mode === 'canvas' || mode === 'outline'
  return (
    <ReactFlowProvider>
      <div className="h-full flex flex-col">
        <TopBar onRun={() => { setMode('run'); void runner.start() }} running={runner.run?.status === 'running'} />
        <div className="flex-1 min-h-0 flex">
          {building && <Palette />}
          <main className="flex-1 min-w-0 relative bg-paper">
            <AnimatePresence mode="wait" initial={false}>
              <motion.div key={mode} className="absolute inset-0"
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.12 }}>
                <ErrorBoundary label={`${mode} view`}>
                  {mode === 'canvas' && <Canvas />}
                  {mode === 'outline' && <OutlineMode />}
                  {mode === 'xml' && <XmlMode />}
                  {mode === 'run' && <RunMode runner={runner} />}
                  {mode === 'results' && <ResultsMode runs={runner.runs} />}
                  {mode === 'explore' && <ExploreMode />}
                </ErrorBoundary>
              </motion.div>
            </AnimatePresence>
          </main>
          {building && <ErrorBoundary label="inspector"><Inspector /></ErrorBoundary>}
        </div>
        <ResultsNotice />
      </div>
    </ReactFlowProvider>
  )
}

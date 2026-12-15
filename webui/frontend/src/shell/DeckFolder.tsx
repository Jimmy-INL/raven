// Where a deck opened from a file lives. A browser never tells the page which folder a picked file
// came from, but a deck that loads its model or input files by relative path (ModuleToLoad="../..",
// Files, ExternalXML) only runs from its own folder. RAVEN Studio looks for an identical copy in the
// RAVEN checkout and plugins and uses it; when there are several, or none, this dialog asks.
import { useEffect, useState } from 'react'
import { motion } from 'motion/react'
import { ArrowUp, Check, Folder, FolderSearch, X } from 'lucide-react'
import { api } from '../lib/api'
import { useDeck } from '../lib/store'

export function useLocateOnOpen() {
  const setDeckDir = useDeck(s => s.setDeckDir)
  const setNeedsFolder = useDeck(s => s.setNeedsFolder)
  // returns the folders found, so the caller can open the picker when it is not a single match
  return async (name: string, xml: string) => {
    const r = await api.locateDeck(name, xml).catch(() => ({ needsFolder: false, folders: [] as string[] }))
    setNeedsFolder(r.needsFolder)
    if (r.needsFolder && r.folders.length === 1) setDeckDir(r.folders[0])
    return r
  }
}

export default function DeckFolder({ suggestions, onClose }: { suggestions: string[]; onClose: () => void }) {
  const deckName = useDeck(s => s.deckName)
  const setDeckDir = useDeck(s => s.setDeckDir)
  const [path, setPath] = useState(suggestions[0] ?? '')
  const [listing, setListing] = useState<Awaited<ReturnType<typeof api.deckDirs>> | null>(null)
  const browse = (p: string) => api.deckDirs(p).then(r => { setListing(r); setPath(r.path) }).catch(() => {})
  useEffect(() => { void browse(suggestions[0] ?? '') }, [suggestions])
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k)
    return () => window.removeEventListener('keydown', k)
  }, [onClose])
  const use = (p: string) => { setDeckDir(p); onClose() }
  return (
    <motion.div className="fixed inset-0 z-[60] grid place-items-center bg-[color-mix(in_srgb,var(--ink)_28%,transparent)] p-6"
      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={onClose}>
      <motion.div role="dialog" aria-label="Where does this deck live?" className="w-full max-w-2xl rounded-l border border-line bg-panel shadow-lift overflow-hidden"
        initial={{ y: 10, scale: 0.98 }} animate={{ y: 0, scale: 1 }} onClick={e => e.stopPropagation()}>
        <div className="flex items-start gap-3 px-5 pt-4 pb-3 border-b border-line">
          <FolderSearch size={18} className="mt-0.5 text-cher shrink-0" aria-hidden />
          <div className="flex-1 min-w-0">
            <h2 className="text-md font-semibold text-ink" style={{ fontStretch: '90%' }}>Where does <span className="font-code text-[15px]">{deckName}</span> live?</h2>
            <p className="mt-0.5 text-xs text-ink-2">This deck loads files by relative path (its model, input files or includes), so RAVEN has to run it from its own folder. A browser cannot tell RAVEN Studio which folder a picked file came from.</p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="Close"><X size={16} /></button>
        </div>
        {suggestions.length > 0 && (
          <div className="px-5 pt-3">
            <h3 className="text-xs font-semibold text-ink-2 mb-1.5">Identical copies found</h3>
            {suggestions.map(s => (
              <button key={s} className="w-full flex items-center gap-2 px-2.5 py-2 rounded-s text-left hover:bg-sunk cursor-pointer" onClick={() => use(s)}>
                <Check size={14} className="text-ok shrink-0" aria-hidden /><span className="font-code text-[12.5px] text-ink truncate">{s}</span>
              </button>
            ))}
          </div>
        )}
        <div className="px-5 pt-3 pb-2">
          <h3 className="text-xs font-semibold text-ink-2 mb-1.5">{suggestions.length ? 'Or choose another folder' : 'No identical copy found. Choose its folder'}</h3>
          <div className="flex gap-2">
            <button className="btn-line" disabled={!listing?.parent} onClick={() => listing?.parent && browse(listing.parent)} aria-label="Parent folder"><ArrowUp size={14} aria-hidden />Up</button>
            <input className="field-code flex-1" value={path} onChange={e => setPath(e.target.value)} onKeyDown={e => e.key === 'Enter' && browse(path)} aria-label="Folder path" spellCheck={false} />
            <button className="btn-line" onClick={() => browse(path)}>Go</button>
          </div>
        </div>
        <div className="max-h-[40vh] overflow-auto px-3 pb-2">
          {listing?.dirs.map(d => (
            <button key={d.path} className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-s text-left text-sm hover:bg-sunk cursor-pointer" onClick={() => browse(d.path)} onDoubleClick={() => use(d.path)}>
              <Folder size={14} className="text-ink-3 shrink-0" aria-hidden />{d.name}
              {d.decks > 0 && <span className="ml-auto chip bg-cher-soft text-cher">{d.decks} XML</span>}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2 px-5 py-3 border-t border-line">
          <span className="text-xs text-ink-2 truncate">Runs from <span className="font-code text-ink">{path || '…'}</span></span>
          <span className="flex-1" />
          <button className="btn-quiet" onClick={onClose}>Cancel</button>
          <button className="btn-primary" disabled={!path} onClick={() => use(path)}>Use this folder</button>
        </div>
      </motion.div>
    </motion.div>
  )
}

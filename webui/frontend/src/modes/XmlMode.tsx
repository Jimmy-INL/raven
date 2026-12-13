// Raw XML with completion from RAVEN's schema. Edits flow back to the deck as you type (when the
// text parses), so switching to the canvas always shows what you wrote.
import { useEffect, useRef, useState } from 'react'
import { EditorView, basicSetup } from 'codemirror'
import { xml } from '@codemirror/lang-xml'
import { EditorState } from '@codemirror/state'
import { AlertTriangle, Check } from 'lucide-react'
import { useDeck } from '../lib/store'
import { parseXML, toXML } from '../lib/deck'
import { api } from '../lib/api'
import type { BlockSummary, NodeSpec } from '../lib/types'

type XmlSchema = { elements: { name: string; top?: boolean; children?: string[]; attributes?: (string | { name: string; values?: string[] })[] }[] }

let schemaPromise: Promise<XmlSchema> | null = null
function completionSchema(): Promise<XmlSchema> {
  return (schemaPromise ??= (async () => {
    const blocks: Record<string, BlockSummary> = await api.blocks()
    const elements: XmlSchema['elements'] = [{ name: 'Simulation', top: true, attributes: ['verbosity', 'printTimeStamps'], children: ['RunInfo', 'TestInfo', 'VariableGroups', ...Object.keys(blocks).filter(b => b !== 'RunInfo')] }]
    const seen = new Map<string, XmlSchema['elements'][number]>()
    const add = (spec: NodeSpec) => {
      const prev = seen.get(spec.name)
      const attributes = spec.attributes.map(a => (a.enum ? { name: a.name, values: a.enum } : a.name))
      const children = spec.children.map(c => c.name)
      if (prev) {
        prev.children = Array.from(new Set([...(prev.children ?? []), ...children]))
        return
      }
      const el = { name: spec.name, children, attributes }
      seen.set(spec.name, el)
      elements.push(el)
      spec.children.forEach(add)
    }
    for (const [block, summary] of Object.entries(blocks)) {
      if (block === 'RunInfo') {
        const ri = await api.blockSpec('RunInfo').catch(() => null)
        if (ri) add(ri)
        continue
      }
      elements.push({ name: block, children: summary.entities })
      const specs = await Promise.all(summary.entities.map(e => api.entity(block, e).catch(() => null)))
      specs.forEach(s => s && add(s))
    }
    return { elements }
  })())
}

export default function XmlMode() {
  const deck = useDeck(s => s.deck)
  const commit = useDeck(s => s.commit)
  const host = useRef<HTMLDivElement>(null)
  const view = useRef<EditorView | null>(null)
  const ownEdit = useRef(false)
  const [error, setError] = useState<string | null>(null)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    let live = true
    const start = (schema?: XmlSchema) => {
      if (!live || !host.current) return
      const doc = view.current?.state.doc.toString() ?? toXML(useDeck.getState().deck)
      view.current?.destroy()
      view.current = new EditorView({
        parent: host.current,
        state: EditorState.create({
          doc,
          extensions: [
            basicSetup, schema ? xml(schema) : xml(),
            EditorView.updateListener.of(u => {
              if (!u.docChanged) return
              try {
                const next = parseXML(u.state.doc.toString())
                ownEdit.current = true
                commit(next)
                setError(null)
              } catch (e) {
                setError((e as Error).message.split('\n')[0])
              }
            }),
          ],
        }),
      })
    }
    start()
    completionSchema().then(s => { if (live) { start(s); setReady(true) } }).catch(() => {})
    return () => { live = false; view.current?.destroy(); view.current = null }
  }, [commit])

  // deck changed elsewhere (undo, inspector): refresh the text
  useEffect(() => {
    if (ownEdit.current) { ownEdit.current = false; return }
    const v = view.current
    if (!v) return
    const text = toXML(deck)
    if (v.state.doc.toString() !== text) v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: text } })
  }, [deck])

  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center gap-2 h-9 px-4 border-b border-line bg-panel text-xs">
        {error ? (
          <span className="flex items-center gap-1.5 text-bad"><AlertTriangle size={13} aria-hidden />{error}. The canvas keeps the last version that parsed.</span>
        ) : (
          <span className="flex items-center gap-1.5 text-ink-2"><Check size={13} className="text-ok" aria-hidden />In sync with the canvas</span>
        )}
        <span className="ml-auto text-ink-3">{ready ? 'Type < for RAVEN elements, a space inside a tag for attributes' : 'Loading RAVEN schema for completion…'}</span>
      </div>
      <div ref={host} className="flex-1 min-h-0 overflow-hidden" />
    </div>
  )
}

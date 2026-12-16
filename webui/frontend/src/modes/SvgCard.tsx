// A view the plugin draws itself (kind "svg"). Studio only hosts it: the markup is the plugin's, the
// linking is Studio's. Parts carry
//   data-part   the id the plugin's spans use (hover lights its text, its text lights it)
//   data-group  parts that light together (e.g. every part of one kind)
//   data-tip    the line shown above the drawing while hovered
//   data-show   a layer id: clicking the part switches the view to that layer
// The SVG is sanitized: no scripts, no event attributes, no foreign objects, no external references.
import { useEffect, useMemo, useRef, useState } from 'react'
import type { SvgView } from '../lib/api'

export function sanitizeSvg(markup: string): string {
  const doc = new DOMParser().parseFromString(markup, 'image/svg+xml')
  if (doc.querySelector('parsererror')) return '<svg xmlns="http://www.w3.org/2000/svg"><text x="8" y="20">The plugin sent SVG that does not parse.</text></svg>'
  doc.querySelectorAll('script, foreignObject, iframe, object, embed, use[href^="http"]').forEach(n => n.remove())
  doc.querySelectorAll('*').forEach(el => {
    for (const a of Array.from(el.attributes)) {
      const v = a.value.trim().toLowerCase()
      if (a.name.startsWith('on') || ((a.name === 'href' || a.name === 'xlink:href') && (v.startsWith('javascript:') || v.startsWith('http')))) el.removeAttribute(a.name)
    }
  })
  return new XMLSerializer().serializeToString(doc.documentElement)
}

// part id -> group, from every layer of every svg view (so the editor can mark a whole group too)
export function partGroups(views: { kind: string }[]): Map<string, string> {
  const out = new Map<string, string>()
  for (const v of views) {
    if (v.kind !== 'svg') continue
    for (const layer of (v as SvgView).layers) {
      for (const m of layer.svg.matchAll(/data-part="([^"]+)"[^>]*?data-group="([^"]+)"/g)) out.set(m[1], m[2])
    }
  }
  return out
}

interface Props {
  v: SvgView
  lit: Set<string>
  active: string | null
  layer?: string                         // forced by a walkthrough step
  focus?: boolean                        // a pin or a step is showing: dim what is not part of it
  onHover: (id: string | null) => void
  onPin: (id: string) => void
}

export default function SvgCard({ v, lit, active, layer: forced, focus, onHover, onPin }: Props) {
  const [layerId, setLayerId] = useState(v.layers[0]?.id)
  useEffect(() => { if (forced && v.layers.some(l => l.id === forced)) setLayerId(forced) }, [forced, v.layers])
  const layer = v.layers.find(l => l.id === layerId) ?? v.layers[0]
  const html = useMemo(() => (layer ? sanitizeSvg(layer.svg) : ''), [layer])
  const host = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<string | null>(null)

  // light the active part, its group, and everything the explorer says is lit
  useEffect(() => {
    const root = host.current
    if (!root) return
    const parts = root.querySelectorAll<SVGElement>('[data-part]')
    const activeGroup = active ? root.querySelector<SVGElement>(`[data-part="${CSS.escape(active)}"]`)?.dataset.group : undefined
    let any = false
    parts.forEach(el => {
      const id = el.dataset.part!, g = el.dataset.group
      const on = lit.has(id) || (!!g && (lit.has(g) || g === activeGroup))
      el.classList.toggle('xp-on', on)
      el.classList.toggle('xp-active', id === active)
      any ||= on
    })
    root.classList.toggle('xp-dimming', any)
    root.classList.toggle('xp-focus', !!focus)
    // never larger than 1.35x the drawing's own size (labels stay label-sized)
    const svg = root.querySelector('svg'), w = svg?.viewBox.baseVal?.width
    if (svg && w) svg.style.maxWidth = `${Math.round(w * 1.35)}px`
  }, [lit, active, html, focus])

  const partOf = (e: React.SyntheticEvent) => (e.target as Element).closest<SVGElement>('[data-part], [data-show], [data-tip]')
  return (
    <article className="rounded-l border border-line bg-panel shadow-1">
      <div className="flex items-center gap-3 px-4 pt-3">
        <h3 className="text-sm font-semibold text-ink">{v.title}</h3>
        {v.layers.length > 1 && v.layers.length <= 8 && (
          <div className="ml-auto flex rounded-s border border-line p-0.5 text-xs" role="tablist" aria-label={`${v.title} layer`}>
            {v.layers.map(l => (
              <button key={l.id} role="tab" aria-selected={l.id === layer?.id} onClick={() => setLayerId(l.id)}
                className={`px-2.5 h-7 rounded-[5px] ${l.id === layer?.id ? 'bg-cherenkov text-on-cherenkov' : 'text-ink-2 hover:bg-sunk'}`}>{l.title}</button>
            ))}
          </div>
        )}
        {v.layers.length > 8 && (
          <select className="ml-auto field h-8 w-auto text-xs" value={layer?.id} onChange={e => setLayerId(e.target.value)} aria-label={`${v.title} layer`}>
            {v.layers.map(l => <option key={l.id} value={l.id}>{l.title}</option>)}
          </select>
        )}
      </div>
      {v.note && <p className="px-4 pt-1.5 text-xs text-ink-3">{v.note}</p>}
      <div className="px-4 pt-2 text-xs text-ink-2 min-h-5 font-code">{tip ?? 'Hover a part; click to pin it.'}</div>
      <div ref={host} className="xp-svg px-4 pb-2" dangerouslySetInnerHTML={{ __html: html }}
        onMouseOver={e => { const el = partOf(e); setTip(el?.dataset.tip ?? null); if (el?.dataset.part) onHover(el.dataset.part) }}
        onMouseLeave={() => { setTip(null); onHover(null) }}
        onClick={e => {
          const el = partOf(e)
          if (el?.dataset.show && v.layers.some(l => l.id === el.dataset.show)) setLayerId(el.dataset.show)
          if (el?.dataset.part) onPin(el.dataset.part)
        }} />
      {(layer?.legend ?? v.legend ?? []).length > 0 && (
        <ul className="px-4 pb-4 pt-1 flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-ink-2">
          {(layer?.legend ?? v.legend ?? []).map((l, k) => <li key={k} className="flex items-center gap-1.5"><span className="w-3 h-3 rounded-[3px] border border-line" style={{ background: l.swatch }} aria-hidden />{l.label}</li>)}
        </ul>
      )}
    </article>
  )
}

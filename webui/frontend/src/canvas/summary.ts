// One-line description of what an entity holds, shown under its name on the canvas.
import type { DeckNode } from '../lib/types'
import type { Entity } from '../lib/graph'

const text = (n: DeckNode | undefined) => (n?.text ?? '').trim()
const child = (n: DeckNode, tag: string) => n.children.find(c => c.tag === tag)
const list = (s: string, max = 4) => {
  const items = s.split(',').map(x => x.trim()).filter(Boolean)
  return items.length > max ? `${items.slice(0, max).join(', ')} +${items.length - max}` : items.join(', ')
}

export function summarize(e: Entity, n: DeckNode): string {
  switch (e.block) {
    case 'Distributions': {
      const parts = n.children.filter(c => !c.children.length && c.text.trim()).slice(0, 3).map(c => `${c.tag} ${c.text.trim()}`)
      return parts.join('  ')
    }
    case 'Samplers': case 'Optimizers': {
      const vars = n.children.filter(c => c.tag === 'variable').map(v => v.attrs.name).filter(Boolean)
      const init = child(n, 'samplerInit')
      const limit = text(init && child(init, 'limit')) || text(child(n, 'samplerInit')) || ''
      const lim = limit && /^\d+$/.test(limit) ? `${limit} samples` : ''
      const objective = text(child(n, 'objective'))
      return [vars.length ? `${vars.length} var${vars.length > 1 ? 's' : ''}: ${list(vars.join(','), 3)}` : '', lim, objective ? `min ${objective}` : ''].filter(Boolean).join('  ')
    }
    case 'DataObjects': {
      const i = list(text(child(n, 'Input')), 3)
      const o = list(text(child(n, 'Output')), 3)
      return i || o ? `${i || '-'}  ->  ${o || '-'}` : ''
    }
    case 'Models': {
      if (n.attrs.ModuleToLoad) return n.attrs.ModuleToLoad.split('/').pop() ?? ''
      const t = text(child(n, 'Target'))
      const f = text(child(n, 'Features'))
      if (t || f) return `${list(f, 3) || '-'}  ->  ${list(t, 2) || '-'}`
      const v = text(child(n, 'variables'))
      return v ? list(v, 5) : n.attrs.subType ?? ''
    }
    case 'OutStreams': {
      const type = text(child(n, 'type'))
      const how = text(child(n, 'actions')?.children.find(c => c.tag === 'how'))
      const plots = n.children.find(c => c.tag === 'plotSettings')?.children.filter(c => c.tag === 'plot').map(p => text(child(p, 'type')))
      if (plots?.length) return `${plots.length} plot${plots.length > 1 ? 's' : ''}: ${list(plots.join(','), 3)}${how ? `  (${how})` : ''}`
      return type || how
    }
    case 'Functions': return n.attrs.file?.split('/').pop() ?? ''
    case 'Files': return n.text.trim()
    default: return ''
  }
}

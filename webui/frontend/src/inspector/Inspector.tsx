// The form for whatever is selected, built from RAVEN's spec of it.
//   Full        every attribute and sub-node the spec allows (default)
//   Essentials  required fields and fields already set; the rest one click away
//   Guided      Essentials plus the spec's explanation under every field
import { useEffect, useMemo, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { Check, ChevronRight, FileText, Info, Link2, Plus, Trash2, Unlink, X } from 'lucide-react'
import { useDeck, type Detail } from '../lib/store'
import { useGraph } from '../lib/useGraph'
import { useEntitySpec, useSpecs } from '../lib/specs'
import { look } from '../lib/blocks'
import { makeNode, scaffold } from '../lib/deck'
import { addRef, findById, portsWithRefs, refsOf, removeEntity, removeRef, renameEntity, type Entity, type PortSpec, type Ref } from '../lib/graph'
import { createAllReferenced, createReferenced, spotBeside, type Target } from '../lib/create'
import type { Issue } from '../lib/issues'
import { Markdown } from '../lib/markdown'
import { useInteraction } from '../canvas/interaction'
import type { AttributeSpec, DeckNode, NodeSpec } from '../lib/types'
import Companions from './Companions'
import type { CompanionSuggestion } from '../lib/api'
import { percent, rankChoices } from '../lib/companions'
import { fetchRoleShares } from '../lib/companionActions'
import FinishWorkflow from './FinishWorkflow'

export default function Inspector() {
  const selected = useDeck(s => s.selected)
  const graph = useGraph()
  const entity = selected ? graph.byId.get(selected) : undefined
  const ref = selected && !entity ? graph.refs.find(r => r.id === selected) : undefined
  const section = useSection(selected && !entity && !ref ? selected : null)
  return (
    <aside className="flex flex-col h-full min-h-0 w-[360px] shrink-0 border-l border-line bg-panel" aria-label="Inspector">
      <AnimatePresence mode="wait" initial={false}>
        <motion.div key={entity?.id ?? ref?.id ?? section?.node.id ?? 'none'} className="flex flex-col h-full min-h-0"
          initial={{ opacity: 0, x: 8 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -6, transition: { duration: 0.08 } }}
          transition={{ duration: 0.16, ease: [0.2, 0.8, 0.2, 1] }}>
          {entity ? <EntityPanel entity={entity} /> : ref ? <WirePanel refId={ref.id} /> : section ? <SectionPanel {...section} /> : <DeckPanel />}
        </motion.div>
      </AnimatePresence>
    </aside>
  )
}

// ---------------------------------------------------------------------------------------------------
function EntityPanel({ entity }: { entity: Entity }) {
  const deck = useDeck(s => s.deck)
  const commit = useDeck(s => s.commit)
  const detail = useDeck(s => s.detail)
  const graph = useGraph()
  const node = graph.nodes.get(entity.id)
  const spec = useEntitySpec(entity.block, entity.type, entity.subType)
  const issues = graph.issuesOf(entity.id)
  const l = look(entity.block)
  const Icon = l.icon
  const [name, setName] = useState(entity.name)
  const rename = () => { if (name.trim() && name !== entity.name) commit(renameEntity(deck, entity, name.trim())); else setName(entity.name) }
  // the deck was replaced while this panel animates out
  if (!node) return null
  return (
    <>
      <header className="px-4 pt-3.5 pb-3 border-b border-line">
        <div className="flex items-center gap-2.5">
          <span className="grid place-items-center w-8 h-8 rounded-s shrink-0" style={{ background: `color-mix(in srgb, ${l.hue} 14%, transparent)`, color: l.hue }}>
            <Icon size={16} strokeWidth={2.1} aria-hidden />
          </span>
          <div className="min-w-0 flex-1">
            <input className="w-full bg-transparent font-code text-[15px] font-medium text-ink rounded-[4px] px-1 -mx-1 hover:bg-sunk focus:bg-sunk focus:outline-none"
              value={name} onChange={e => setName(e.target.value)} onBlur={rename} onKeyDown={e => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
              data-field={`${entity.id}@name`} aria-label="Entity name" spellCheck={false} />
            <div className="text-2xs text-ink-2">{l.noun} / {entity.type}{entity.subType ? ` / ${entity.subType}` : ''}</div>
          </div>
          <button className="icon-btn hover:text-bad" onClick={() => commit(removeEntity(deck, entity), null)} aria-label={`Delete ${entity.name}`} title="Delete (Del)">
            <Trash2 size={15} />
          </button>
        </div>
        {spec?.description && <Doc text={spec.description} summary={spec.summary} />}
      </header>
      <div className="flex-1 min-h-0 overflow-auto">
        {issues.length > 0 && (
          <div className="mx-4 mt-3 rounded-m border border-warn/30 bg-warn-soft px-3 py-2">
            <p className="text-sm font-medium text-ink mb-1">{issues.length === 1 ? '1 thing' : `${issues.length} things`} to finish</p>
            <ul className="space-y-0.5">
              {issues.map((i, k) => <li key={k} className={`text-xs ${i.kind === 'error' || i.kind === 'dangling' ? 'text-bad' : 'text-ink-2'}`}>{i.message}{i.kind === 'dangling' && i.nodeId && <FixMissing refId={i.nodeId} />}{i.kind === 'untyped' && i.nodeId && i.fixType && <FixType refId={i.nodeId} type={i.fixType} />}</li>)}
            </ul>
            <CreateAllMissing issues={issues} />
          </div>
        )}
        <Connections entity={entity} spec={spec} />
        <Companions entity={entity} />
        {spec ? (
          <NodeFields node={node} spec={spec} depth={0} detail={detail} entityId={entity.id} />
        ) : (
          <p className="px-4 py-4 text-sm text-ink-2">Loading RAVEN's description of {entity.type}…</p>
        )}
      </div>
    </>
  )
}

function Doc({ text, summary }: { text: string; summary?: string }) {
  const [expanded, setExpanded] = useState(true)
  const long = text.length > (summary?.length ?? 0) + 20
  return (
    <div className="mt-2.5 text-xs text-ink-2 leading-[18px]">
      {expanded || !long ? <Markdown text={text} /> : <Markdown text={summary ?? text} />}
      {long && (
        <button className="mt-0.5 text-2xs font-medium text-cher hover:underline cursor-pointer" onClick={() => setExpanded(!expanded)}>
          {expanded ? 'Show less' : 'Read RAVEN docs'}
        </button>
      )}
    </div>
  )
}

// ---- connections (a click alternative to drawing wires) -----------------------------------------
function Connections({ entity, spec }: { entity: Entity; spec?: NodeSpec }) {
  const graph = useGraph()
  const ports = useMemo(() => portsWithRefs(entity, spec, graph.refs), [entity, spec, graph.refs])
  const mine = graph.refs.filter(r => r.from === entity.id)
  const readers = graph.refs.filter(r => r.to === entity.id)
  if (!ports.length && !readers.length) return null
  return (
    <section className="px-4 pt-3 pb-1">
      <h3 className="text-xs font-semibold text-ink mb-1.5">Connections</h3>
      <div className="rounded-m border border-line divide-y divide-line">
        {ports.map(p => <PortLine key={p.role} entity={entity} port={p} />)}
        {readers.length > 0 && (
          <div className="px-2.5 py-2">
            <div className="text-2xs text-ink-3 mb-1">Used by</div>
            <div className="flex flex-wrap gap-1">
              {readers.map(r => {
                const from = graph.byId.get(r.from)
                return from ? <EntityChip key={r.id} e={from} role={r.role} /> : null
              })}
            </div>
          </div>
        )}
      </div>
      {mine.some(r => !r.to && !r.external) && <p className="mt-1 text-2xs text-bad">Names in red are not in this deck: see the issues above to create them.</p>}
      {mine.filter(r => r.external).map(r => (
        <p key={r.id} className="mt-1 text-2xs text-ink-3" data-external={r.id}>
          <span className="font-code">{r.targetName}</span> is not in this file: its block is loaded from {r.external} (ExternalXML).
        </p>
      ))}
    </section>
  )
}

function PortLine({ entity, port }: { entity: Entity; port: PortSpec }) {
  const deck = useDeck(s => s.deck)
  const commit = useDeck(s => s.commit)
  const graph = useGraph()
  const wired = graph.refs.filter(r => r.from === entity.id && r.role === port.role)
  const options = graph.entities.filter(e => e.id !== entity.id && port.accepts.includes(e.block) && !wired.some(w => w.to === e.id))
  const canAdd = port.many || !wired.length
  return (
    <div className="flex items-start gap-2 px-2.5 py-1.5">
      <span className={`w-[92px] shrink-0 pt-1 text-xs ${port.required && !wired.length ? 'text-warn font-medium' : 'text-ink-2'}`}>
        {port.role === 'distribution' ? 'distributions' : port.role}{port.required && '*'}
      </span>
      <div className="flex-1 min-w-0 flex flex-wrap gap-1 items-center">
        {wired.map(r => {
          const to = r.to ? graph.byId.get(r.to) : undefined
          return (
            <span key={r.id} className="group inline-flex items-center gap-1 h-6 pl-1.5 pr-0.5 rounded-s border border-line bg-panel-2 font-code text-[12px]"
              title={r.external ? `from ${r.external}` : undefined}>
              {to ? <span className="w-1.5 h-1.5 rounded-full" style={{ background: look(to.block).hue }} />
                : r.external ? <FileText size={11} className="text-ink-3" aria-hidden /> : <Unlink size={11} className="text-bad" aria-hidden />}
              <span className={to ? 'text-ink' : r.external ? 'text-ink-2' : 'text-bad'}>{r.path.includes('variable[') ? `${r.path.match(/variable\[([^\]]+)\]/)?.[1]}: ` : ''}{r.targetName}</span>
              {r.implicit ? <span className="pr-1 text-2xs text-ink-3" title="Named in the plot settings">in plot</span> : (
                <button className="grid place-items-center w-4 h-4 rounded-[3px] text-ink-3 hover:text-bad hover:bg-bad-soft cursor-pointer" onClick={() => commit(removeRef(deck, r.id))} aria-label={`Disconnect ${r.targetName}`}>
                  <X size={11} />
                </button>
              )}
            </span>
          )
        })}
        {canAdd && options.length > 0 && (
          <select className="h-6 rounded-s border border-dashed border-line-2 bg-transparent text-2xs text-ink-2 px-1 cursor-pointer hover:border-cher hover:text-cher"
            value="" onChange={e => { const to = graph.byId.get(e.target.value); if (to) commit(addRef(deck, entity, port, to)) }}
            aria-label={`Connect ${port.role}`}>
            <option value="">+ connect</option>
            {options.map(o => <option key={o.id} value={o.id}>{o.name} ({o.type})</option>)}
          </select>
        )}
        {!wired.length && !options.length && <span className="text-2xs text-ink-3 pt-1">add a {port.accepts.map(b => look(b).noun.toLowerCase()).join(' or ')} first</span>}
      </div>
    </div>
  )
}

function EntityChip({ e, role }: { e: Entity; role?: string }) {
  const select = useDeck(s => s.select)
  const setFocus = useInteraction(s => s.setFocus)
  return (
    <button className="inline-flex items-center gap-1 h-6 px-1.5 rounded-s border border-line bg-panel-2 font-code text-[12px] text-ink hover:border-cher cursor-pointer"
      onClick={() => { select(e.id); setFocus(e.id) }}>
      <span className="w-1.5 h-1.5 rounded-full" style={{ background: look(e.block).hue }} />{e.name}
      {role && <span className="text-ink-3">/{role}</span>}
    </button>
  )
}

// ---- schema-driven fields -----------------------------------------------------------------------
const REF_TAGS = new Set(['Input', 'Output', 'Model', 'Sampler', 'Optimizer', 'Function', 'SolutionExport', 'TargetEvaluation', 'Restart',
  'ConstantSource', 'ROM', 'Constraint', 'ImplicitConstraint', 'Source', 'distribution', 'source'])

function NodeFields({ node, spec, depth, detail, entityId }: { node: DeckNode; spec: NodeSpec; depth: number; detail: Detail; entityId: string }) {
  const update = useDeck(s => s.update)
  const [showAll, setShowAll] = useState(false)
  const full = detail === 'full' || showAll
  const guided = detail === 'guided'
  const setAttr = (k: string, v: string) => update(node.id, n => {
    const attrs = { ...n.attrs }
    if (v === '') delete attrs[k]; else attrs[k] = v
    return { ...n, attrs }
  })
  const attrs = spec.attributes.filter(a => (depth > 0 || a.name !== 'name') && (full || a.required || node.attrs[a.name] !== undefined))
  const hiddenAttrs = spec.attributes.length - attrs.length - (depth === 0 && spec.attributes.some(a => a.name === 'name') ? 1 : 0)
  // children present in the deck, grouped by tag, plus spec children not yet present
  const present = node.children
  const absent = spec.children.filter(c => !present.some(p => p.tag === c.name) && !(depth === 0 && REF_TAGS.has(c.name) && c.attributes.some(a => a.name === 'class')))
  const required = absent.filter(c => (c.minOccurs ?? 0) > 0)
  const optional = absent.filter(c => (c.minOccurs ?? 0) === 0)
  const showText = !!spec.contentType.type && !node.children.length
  const extra = Object.keys(node.attrs).filter(k => !spec.attributes.some(a => a.name === k))
  return (
    <div className={depth === 0 ? 'px-4 py-3 space-y-3' : 'space-y-2.5'}>
      {showText && <TextField node={node} spec={spec} guided={guided} />}
      {attrs.length > 0 && (
        <div className="grid grid-cols-1 gap-2.5">
          {attrs.map(a => <AttrField key={a.name} field={`${node.id}@${a.name}`} spec={a} value={node.attrs[a.name] ?? ''} onChange={v => setAttr(a.name, v)} guided={guided} />)}
        </div>
      )}
      {extra.length > 0 && <p className="text-2xs text-bad">Not in RAVEN's spec: {extra.map(e => `${e}="${node.attrs[e]}"`).join(', ')}</p>}
      {present.filter(c => !(depth === 0 && REF_TAGS.has(c.tag) && (c.attrs.class !== undefined || c.tag === 'source')) && c.tag !== 'distribution')
        .map(c => <ChildBlock key={c.id} node={c} parent={node} spec={spec.children.find(s => s.name === c.tag)} depth={depth} detail={detail} entityId={entityId} />)}
      {required.map(c => <AddChild key={c.name} parent={node} spec={c} required />)}
      {full && optional.length > 0 && <OptionalChildren parent={node} options={optional} />}
      {!full && (hiddenAttrs > 0 || optional.length > 0) && (
        <button className="text-2xs font-medium text-cher hover:underline cursor-pointer" onClick={() => setShowAll(true)}>
          Show all {hiddenAttrs + optional.length} optional settings
        </button>
      )}
    </div>
  )
}

function ChildBlock({ node, parent, spec, depth, detail, entityId }: { node: DeckNode; parent: DeckNode; spec?: NodeSpec; depth: number; detail: Detail; entityId: string }) {
  const update = useDeck(s => s.update)
  const [open, setOpen] = useState(true)
  const remove = () => update(parent.id, p => ({ ...p, children: p.children.filter(c => c.id !== node.id) }))
  const leaf = !node.children.length && (spec ? !spec.children.length : true)
  if (leaf && spec && !spec.attributes.length) {
    return <TextField node={node} spec={spec} guided={detail === 'guided'} onRemove={(spec.minOccurs ?? 0) > 0 ? undefined : remove} label={node.tag} />
  }
  const title = node.attrs.name ? <>{node.tag} <span className="text-ink-2">{node.attrs.name}</span></> : node.tag
  return (
    <div className="rounded-m border border-line">
      <div className="flex items-center gap-1.5 h-8 pl-1.5 pr-1">
        <button className="flex items-center gap-1 flex-1 min-w-0 h-7 rounded-s px-1 text-left hover:bg-sunk cursor-pointer" onClick={() => setOpen(!open)} aria-expanded={open}>
          <ChevronRight size={13} className="text-ink-3 transition-transform duration-150 shrink-0" style={{ transform: open ? 'rotate(90deg)' : undefined }} aria-hidden />
          <span className="font-code text-[12.5px] text-ink truncate">{title}</span>
          {!spec && <span className="chip bg-warn-soft text-warn ml-1">not in spec</span>}
        </button>
        {(spec?.minOccurs ?? 0) === 0 && (
          <button className="icon-btn w-6 h-6 hover:text-bad" onClick={remove} aria-label={`Remove ${node.tag}`}><X size={13} /></button>
        )}
      </div>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.16, ease: [0.2, 0.8, 0.2, 1] }} className="overflow-hidden">
            <div className="px-2.5 pb-2.5 pt-0.5 border-t border-line">
              {spec ? <NodeFields node={node} spec={spec} depth={depth + 1} detail={detail} entityId={entityId} />
                : <RawNode node={node} />}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

function RawNode({ node }: { node: DeckNode }) {
  return <pre className="mt-2 text-2xs font-code text-ink-2 whitespace-pre-wrap">{node.children.length ? `${node.children.length} sub-nodes; edit in XML` : node.text}</pre>
}

function FieldLabel({ name, type, required, guided, description, def }: { name: string; type?: string | null; required?: boolean; guided: boolean; description?: string; def?: string | null }) {
  const [tip, setTip] = useState(false)
  return (
    <span className="flex items-center gap-1.5 mb-1 min-w-0">
      <span className="font-code text-[12px] text-ink truncate">{name}</span>
      {required && <span className="text-warn text-xs" aria-label="required">*</span>}
      {type && type !== name && <span className="text-2xs text-ink-3 truncate">{type.replace(/_/g, ' ')}</span>}
      {def != null && def !== '' && <span className="text-2xs text-ink-3 truncate">default {def}</span>}
      {description && !guided && (
        <span className="relative ml-auto">
          <button type="button" className="grid place-items-center w-5 h-5 rounded-full text-ink-3 hover:text-cher cursor-help" onMouseEnter={() => setTip(true)} onMouseLeave={() => setTip(false)} onFocus={() => setTip(true)} onBlur={() => setTip(false)} aria-label={`About ${name}`}>
            <Info size={12} />
          </button>
          <AnimatePresence>
            {tip && (
              <motion.span className="absolute right-0 top-6 z-30 w-72 rounded-m border border-line bg-panel p-2.5 text-2xs text-ink-2 shadow-lift"
                initial={{ opacity: 0, y: -3 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.12 }}>
                <Markdown text={description} />
              </motion.span>
            )}
          </AnimatePresence>
        </span>
      )}
    </span>
  )
}

function AttrField({ spec, value, onChange, guided, field }: { spec: AttributeSpec; value: string; onChange: (v: string) => void; guided: boolean; field?: string }) {
  const missing = spec.required && !value.trim()
  return (
    <label className="block min-w-0" data-field={field}>
      <FieldLabel name={spec.name} type={spec.type} required={spec.required} guided={guided} description={spec.description} def={spec.default} />
      <ValueInput type={spec.type} enumList={spec.enum} value={value} onChange={onChange} placeholder={spec.default ?? ''} missing={missing} />
      {guided && spec.description && <Markdown className="mt-1 text-2xs text-ink-2 leading-[15px]" text={spec.description} />}
    </label>
  )
}

function TextField({ node, spec, guided, onRemove, label }: { node: DeckNode; spec: NodeSpec; guided: boolean; onRemove?: () => void; label?: string }) {
  const update = useDeck(s => s.update)
  const missing = (spec.minOccurs ?? 1) > 0 && !node.text.trim()
  return (
    <div className="block min-w-0" data-field={node.id}>
      <div className="flex items-center">
        <div className="flex-1 min-w-0"><FieldLabel name={label ?? 'value'} type={spec.contentType.type} required={(spec.minOccurs ?? 0) > 0} guided={guided} description={spec.description} /></div>
        {onRemove && <button className="icon-btn w-5 h-5 -mt-1 hover:text-bad" onClick={onRemove} aria-label={`Remove ${label}`}><X size={12} /></button>}
      </div>
      <ValueInput type={spec.contentType.type} enumList={spec.contentType.enum} value={node.text} missing={missing}
        onChange={v => update(node.id, n => ({ ...n, text: v }))} ariaLabel={label ?? spec.name} />
      {guided && spec.description && <Markdown className="mt-1 text-2xs text-ink-2 leading-[15px]" text={spec.description} />}
    </div>
  )
}

function ValueInput({ type, enumList, value, onChange, placeholder, missing, ariaLabel }: {
  type: string | null; enumList: string[] | null; value: string; onChange: (v: string) => void; placeholder?: string; missing?: boolean; ariaLabel?: string
}) {
  const ring = missing ? 'border-warn/60 bg-warn-soft' : ''
  if (type === 'bool' && !enumList) {
    const on = /^(true|t|yes|y|1)$/i.test(value)
    return (
      <div className="flex items-center gap-2 h-8">
        <button type="button" role="switch" aria-checked={on} aria-label={ariaLabel}
          className={`relative w-9 h-5 rounded-full transition-colors duration-150 cursor-pointer ${on ? 'bg-cher' : 'bg-line-2'}`}
          onClick={() => onChange(on ? 'False' : 'True')}>
          <motion.span className="absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white shadow-1" animate={{ x: on ? 16 : 0 }} transition={{ type: 'spring', stiffness: 700, damping: 40 }} />
        </button>
        <span className="text-xs text-ink-2">{value ? (on ? 'True' : 'False') : 'not set'}</span>
      </div>
    )
  }
  if (enumList?.length) {
    return (
      <select className={`field ${ring}`} value={value} onChange={e => onChange(e.target.value)} aria-label={ariaLabel}>
        <option value="">{placeholder ? `default (${placeholder})` : 'choose…'}</option>
        {enumList.map(o => <option key={o}>{o}</option>)}
      </select>
    )
  }
  const numeric = type === 'float' || type === 'integer' || type === 'float_or_int'
  const listy = type?.includes('list')
  const bad = numeric && value.trim() !== '' && Number.isNaN(Number(value))
  return (
    <>
      <input className={`field-code ${ring} ${bad ? '!border-bad' : ''}`} value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder || (listy ? 'comma, separated' : '')}
        inputMode={numeric ? 'decimal' : undefined} spellCheck={false} aria-label={ariaLabel} aria-invalid={bad || undefined} />
      {bad && <span className="block mt-0.5 text-2xs text-bad">Expected a {type === 'integer' ? 'whole number' : 'number'}</span>}
    </>
  )
}

function AddChild({ parent, spec, required }: { parent: DeckNode; spec: NodeSpec; required?: boolean }) {
  const update = useDeck(s => s.update)
  const add = () => update(parent.id, p => ({ ...p, children: [...p.children, spec.attributes.some(a => a.name === 'name') ? { ...scaffold(spec), attrs: { ...scaffold(spec).attrs, name: '' } } : scaffold(spec)] }))
  return (
    <button className={`w-full flex items-center gap-1.5 h-8 px-2.5 rounded-m border border-dashed text-xs cursor-pointer transition-colors ${required ? 'border-warn/60 text-warn hover:bg-warn-soft' : 'border-line-2 text-ink-2 hover:border-cher hover:text-cher'}`} onClick={add} data-field={`${parent.id}/${spec.name}`}>
      <Plus size={13} aria-hidden /> Add <span className="font-code">{spec.name}</span>{required && <span className="ml-auto text-2xs">required</span>}
    </button>
  )
}

function OptionalChildren({ parent, options }: { parent: DeckNode; options: NodeSpec[] }) {
  const update = useDeck(s => s.update)
  const [open, setOpen] = useState(true)
  return (
    <div>
      <button className="flex items-center gap-1 text-2xs font-medium text-ink-2 hover:text-cher cursor-pointer" onClick={() => setOpen(!open)} aria-expanded={open}>
        <ChevronRight size={12} style={{ transform: open ? 'rotate(90deg)' : undefined }} className="transition-transform" aria-hidden />
        {options.length} optional sub-node{options.length > 1 ? 's' : ''}
      </button>
      {open && (
        <div className="mt-1.5 flex flex-wrap gap-1">
          {options.map(c => (
            <button key={c.name} title={c.summary ?? c.description}
              className="inline-flex items-center gap-1 h-6 px-1.5 rounded-s border border-line text-2xs font-code text-ink-2 hover:border-cher hover:text-cher cursor-pointer"
              onClick={() => update(parent.id, p => ({ ...p, children: [...p.children, scaffold(c)] }))}>
              <Plus size={11} aria-hidden />{c.name}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

// ---- wire selected ------------------------------------------------------------------------------
function WirePanel({ refId }: { refId: string }) {
  const deck = useDeck(s => s.deck)
  const commit = useDeck(s => s.commit)
  const graph = useGraph()
  const ref = graph.refs.find(r => r.id === refId)
  if (!ref) return null
  const from = graph.byId.get(ref.from)
  const to = ref.to ? graph.byId.get(ref.to) : undefined
  const node = findById(deck, ref.id)
  return (
    <div className="px-4 py-4 space-y-3">
      <h2 className="panel-title flex items-center gap-1.5"><Link2 size={15} className="text-cher" aria-hidden />Connection</h2>
      <div className="flex items-center gap-2 flex-wrap">
        {from && <EntityChip e={from} />}<span className="text-xs text-ink-2">{ref.path} =</span>{to ? <EntityChip e={to} /> : <span className={`font-code text-sm ${ref.external ? 'text-ink-2' : 'text-bad'}`}>{ref.targetName}{ref.external && <span className="font-sans text-2xs text-ink-3"> from {ref.external}</span>}</span>}
      </div>
      {node && <pre className="rounded-m bg-sunk p-2.5 text-2xs font-code text-ink overflow-auto">{`<${node.tag}${Object.entries(node.attrs).map(([k, v]) => ` ${k}="${v}"`).join('')}>${node.text}</${node.tag}>`}</pre>}
      <button className="btn-line text-bad" onClick={() => commit(removeRef(deck, ref.id), null)}><Unlink size={14} aria-hidden />Disconnect</button>
    </div>
  )
}

// ---- nothing selected: the deck itself ----------------------------------------------------------
function DeckPanel() {
  const deck = useDeck(s => s.deck)
  const detail = useDeck(s => s.detail)
  const graph = useGraph()
  const runInfo = deck.children.find(c => c.tag === 'RunInfo')
  const select = useDeck(s => s.select)
  const setFocus = useInteraction(s => s.setFocus)
  const todo = graph.issues
  return (
    <>
      <header className="px-4 pt-3.5 pb-3 border-b border-line">
        <h2 className="panel-title">Deck</h2>
        <p className="mt-0.5 text-xs text-ink-2">{graph.entities.length} entities, {graph.refs.filter(r => r.to).length} connections. Select anything on the canvas to edit it.</p>
      </header>
      <div className="flex-1 min-h-0 overflow-auto">
        <FinishWorkflow />
        {todo.length > 0 && (
          <section className="px-4 pt-3">
            <h3 className="text-xs font-semibold text-ink mb-1.5">To finish ({todo.length})</h3>
            <ul className="rounded-m border border-line divide-y divide-line">
              {todo.slice(0, 30).map((i, k) => {
                const e = i.entityId ? graph.byId.get(i.entityId) : undefined
                return (
                  <li key={k}>
                    <button className="w-full flex items-start gap-2 px-2.5 py-1.5 text-left hover:bg-sunk cursor-pointer" onClick={() => { if (e) { select(e.id); setFocus(e.id) } }}>
                      <span className={`mt-1.5 w-1.5 h-1.5 rounded-full shrink-0 ${i.kind === 'error' || i.kind === 'dangling' ? 'bg-bad' : 'bg-warn'}`} />
                      <span className="min-w-0">
                        {e && <span className="font-code text-[12px] text-ink">{e.name} </span>}
                        <span className="text-xs text-ink-2">{i.message}</span>
                      </span>
                    </button>
                    {i.kind === 'dangling' && i.nodeId && <div className="pl-6 pr-2.5 pb-1.5 -mt-1"><FixMissing refId={i.nodeId} /></div>}
                    {i.kind === 'untyped' && i.nodeId && i.fixType && <div className="pl-6 pr-2.5 pb-1.5 -mt-1"><FixType refId={i.nodeId} type={i.fixType} /></div>}
                  </li>
                )
              })}
            </ul>
            <CreateAllMissing issues={todo} />
          </section>
        )}
        {runInfo && <RunInfoForm node={runInfo} detail={detail} />}
      </div>
    </>
  )
}

function RunInfoForm({ node, detail }: { node: DeckNode; detail: Detail }) {
  const update = useDeck(s => s.update)
  const spec = useSpecs(s => s.runInfo)
  const get = (tag: string) => node.children.find(c => c.tag === tag)
  const set = (tag: string, v: string) => {
    const existing = get(tag)
    if (existing) update(existing.id, n => ({ ...n, text: v }))
    else update(node.id, n => ({ ...n, children: [...n.children, makeNode(tag, {}, v)] }))
  }
  const fields = ['WorkingDir', 'Sequence', 'batchSize', 'JobName', 'internalParallel', 'globalSeed']
  const shown = detail === 'full' ? fields : fields.filter(f => f === 'WorkingDir' || f === 'Sequence' || f === 'batchSize' || get(f))
  return (
    <section className="px-4 py-3">
      <h3 className="text-xs font-semibold text-ink mb-2">Run settings</h3>
      <div className="space-y-2.5">
        {shown.map(f => {
          const fs = spec?.children.find(c => c.name === f)
          return (
            <label key={f} className="block">
              <FieldLabel name={f} type={fs?.contentType.type} guided={detail === 'guided'} description={fs?.description} />
              <ValueInput type={fs?.contentType.type ?? 'string'} enumList={fs?.contentType.enum ?? null} value={get(f)?.text ?? ''} onChange={v => set(f, v)} ariaLabel={f} />
              {detail === 'guided' && fs?.description && <Markdown className="mt-1 text-2xs text-ink-2" text={fs.description} />}
            </label>
          )
        })}
      </div>
    </section>
  )
}


// ---- deck sections (RunInfo, TestInfo, a VariableGroups Group): edited from their spec ------------
const SECTIONS = ['RunInfo', 'TestInfo', 'VariableGroups']

// the selected node, if it is a deck section or a <Group> inside VariableGroups
function useSection(id: string | null): { node: DeckNode; block: string; spec: NodeSpec } | null {
  const deck = useDeck(s => s.deck)
  const sections = useSpecs(s => s.sections)
  if (!id) return null
  for (const sec of deck.children) {
    if (!SECTIONS.includes(sec.tag)) continue
    const spec = sections[sec.tag]
    if (!spec) continue
    if (sec.id === id) return { node: sec, block: sec.tag, spec }
    const group = sec.tag === 'VariableGroups' ? sec.children.find(c => c.id === id) : undefined
    const groupSpec = spec.children.find(c => c.name === 'Group')
    if (group && groupSpec) return { node: group, block: sec.tag, spec: groupSpec }
  }
  return null
}

function SectionPanel({ node, block, spec }: { node: DeckNode; block: string; spec: NodeSpec }) {
  const detail = useDeck(s => s.detail)
  const commit = useDeck(s => s.commit)
  const deck = useDeck(s => s.deck)
  const l = look(block)
  const Icon = l.icon
  const isGroup = node.tag === 'Group'
  const remove = () => {
    const children = isGroup
      ? deck.children.map(c => (c.tag === 'VariableGroups' ? { ...c, children: c.children.filter(g => g.id !== node.id) } : c))
      : deck.children.filter(c => c.id !== node.id)
    commit({ ...deck, children }, null)
  }
  return (
    <>
      <header className="px-4 pt-3.5 pb-3 border-b border-line">
        <div className="flex items-center gap-2.5">
          <span className="grid place-items-center w-8 h-8 rounded-s shrink-0" style={{ background: `color-mix(in srgb, ${l.hue} 14%, transparent)`, color: l.hue }}>
            <Icon size={16} strokeWidth={2.1} aria-hidden />
          </span>
          <div className="min-w-0 flex-1">
            <div className="font-code text-[15px] font-medium text-ink">{isGroup ? node.attrs.name || 'Group' : block}</div>
            <div className="text-2xs text-ink-2">{isGroup ? 'VariableGroups / Group' : l.noun}{!isGroup && spec.children.length ? ` · ${spec.children.length} settings` : ''}</div>
          </div>
          {block !== 'RunInfo' && (
            <button className="icon-btn hover:text-bad" onClick={remove} aria-label={`Delete ${isGroup ? node.attrs.name : block}`} title="Delete"><Trash2 size={15} /></button>
          )}
        </div>
        {spec.description && <Doc text={spec.description} summary={spec.summary} />}
      </header>
      <div className="flex-1 min-h-0 overflow-auto">
        <NodeFields node={node} spec={spec} depth={0} detail={detail} entityId={node.id} />
      </div>
    </>
  )
}

// ---- create what a dangling reference names (user action only; never on load) --------------------
// One commit per click, so one undo removes everything the click created. Each new entity lands beside
// the entity that references it. If the deck changed while the schema loaded, the create runs again on it.
async function createMissing(refIds: string[], pick?: Target): Promise<{ created: number; skipped: { ref: Ref; choices: Target[] }[] }> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const before = useDeck.getState().deck
    const refs = refsOf(before).filter(r => !r.to && !r.external && refIds.includes(r.id))
    if (!refs.length) return { created: 0, skipped: [] }
    let out: Awaited<ReturnType<typeof createAllReferenced>>
    if (pick) {
      const one = await createReferenced(before, refs[0], pick)
      out = 'choices' in one ? { deck: before, created: [], skipped: [{ ref: refs[0], choices: one.choices }] }
        : { deck: one.deck, created: [{ entity: one.entity, ref: refs[0] }], skipped: [] }
    } else {
      out = await createAllReferenced(before, refs)
    }
    const s = useDeck.getState()
    if (s.deck !== before) continue
    let layout = s.layout
    for (const c of out.created) {
      const pos = spotBeside(layout, c.ref)
      if (pos) { layout = { ...layout, [c.entity.id]: pos }; s.moveNode(c.entity.id, pos) }
    }
    s.commit(out.deck)
    // keep what was created in view, beside the entity that names it
    if (out.created.length) useInteraction.getState().setReveal({ anchor: out.created[0].ref.from, ids: out.created.map(c => c.entity.id) })
    return { created: out.created.length, skipped: out.skipped }
  }
  return { created: 0, skipped: [] }
}

// write the type of the entity a reference already finds onto the reference (one undo step)
function FixType({ refId, type }: { refId: string; type: string }) {
  const update = useDeck(s => s.update)
  return (
    <span className="block mt-0.5">
      <button className="inline-flex items-center gap-0.5 text-2xs font-medium text-cher hover:underline cursor-pointer"
        onClick={() => update(refId, n => ({ ...n, attrs: { ...n.attrs, type } }))}>
        <Check size={11} aria-hidden />Set type to {type}
      </button>
    </span>
  )
}

function FixMissing({ refId }: { refId: string }) {
  const [choices, setChoices] = useState<Target[] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const run = async (pick?: Target) => {
    setBusy(true); setError(null)
    try {
      const { skipped } = await createMissing([refId], pick)
      const ask = skipped.find(s => s.ref.id === refId)?.choices ?? null
      setChoices(ask)
      if (ask && !ask.length) setError('RAVEN\'s list of types has not loaded; try again in a moment.')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }
  const manyBlocks = !!choices && new Set(choices.map(c => c.block)).size > 1
  // most used first: how often RAVEN's decks with the referencing entity's kind fill this role with each type
  const graph = useGraph()
  const ref = graph.refs.find(r => r.id === refId)
  const from = ref ? graph.byId.get(ref.from) : undefined
  const [shares, setShares] = useState<{ key: string; list: CompanionSuggestion[] | null } | null>(null)
  const [more, setMore] = useState(false)
  const anchorKey = from ? `${from.block}/${from.type}/${from.subType ?? ''}` : ''
  useEffect(() => {
    if (!choices?.length || !from || shares?.key === anchorKey) return
    let live = true
    fetchRoleShares(from).then(list => { if (live) setShares({ key: anchorKey, list }) })
    return () => { live = false }
  }, [choices, anchorKey])  // eslint-disable-line react-hooks/exhaustive-deps
  const ranked = useMemo(() => rankChoices(choices ?? [], ref?.role ?? '', shares?.key === anchorKey ? shares.list : null),
    [choices, ref?.role, shares, anchorKey])
  const chip = (c: Target & { share?: number }) => (
    <button key={`${c.block}/${c.type}`} disabled={busy} onClick={() => run(c)}
      title={c.share !== undefined && ranked.of ? `in ${percent(c.share)} of ${ranked.of} RAVEN decks with ${from?.type ?? 'it'}` : undefined}
      className="rounded-[4px] border border-line bg-panel px-1.5 py-px font-code text-2xs text-ink hover:bg-sunk cursor-pointer disabled:opacity-50">
      {manyBlocks ? `${c.block} / ${c.type}` : c.type}
      {c.share !== undefined && <>{' '}<span className="ml-0.5 font-sans text-ink-3">{percent(c.share)}</span></>}
    </button>
  )
  const shown = ranked.top.length ? ranked.top : ranked.rest
  return (
    <span className="block mt-0.5">
      {!choices?.length && (
        <button className="inline-flex items-center gap-0.5 text-2xs font-medium text-cher hover:underline cursor-pointer disabled:opacity-50" disabled={busy} onClick={() => run()}>
          <Plus size={11} aria-hidden />Create it
        </button>
      )}
      {!!choices?.length && (
        <span className="flex flex-wrap items-center gap-1" aria-label="Create it as">
          <span className="text-2xs text-ink-2">Create it as:</span>
          {shown.map(chip)}
          {ranked.top.length > 0 && ranked.rest.length > 0 && (more ? ranked.rest.map(chip) : (
            <button className="text-2xs font-medium text-ink-2 hover:text-ink hover:underline cursor-pointer" onClick={() => setMore(true)}
              aria-label={`${ranked.rest.length} more types`}>more ({ranked.rest.length})...</button>
          ))}
          <button className="icon-btn w-4 h-4" onClick={() => { setChoices(null); setMore(false) }} aria-label="Cancel"><X size={11} /></button>
        </span>
      )}
      {error && <span className="block text-2xs text-bad">{error}</span>}
    </span>
  )
}

function CreateAllMissing({ issues }: { issues: Issue[] }) {
  const ids = issues.filter(i => i.kind === 'dangling' && i.nodeId).map(i => i.nodeId!)
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<string | null>(null)
  if (ids.length < 2) return null
  const run = async () => {
    setBusy(true); setNote(null)
    try {
      const { skipped } = await createMissing(ids)
      setNote(skipped.length ? `${skipped.length} need a type: use Create it on ${skipped.length === 1 ? 'it' : 'each'}.` : null)
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="mt-1.5">
      <button className="inline-flex items-center gap-1 text-xs font-medium text-cher hover:underline cursor-pointer disabled:opacity-50" disabled={busy} onClick={run}>
        <Plus size={12} aria-hidden />Create all missing ({ids.length})
      </button>
      {note && <p className="text-2xs text-ink-2">{note}</p>}
    </div>
  )
}

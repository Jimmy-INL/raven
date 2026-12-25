// Companion graph, the pure parts: which way a suggestion is wired, which ones count as "common
// extras", how a suggestion reads, and when a partial deck is close enough to a workflow template to
// offer finishing it with the form. The numbers always come from the server (backend/companions.py).
import type { CompanionKind, CompanionSuggestion, CompanionTemplateMatch, WorkflowInfo } from './api'
import { NODE_W } from './layout'

// A co-occurring type whose lift (share next to the anchor / share over all decks) is within 5% of 1
// says nothing about the anchor: Print sits in 95% of decks with a MonteCarlo and in 95% of all decks
// (lift 1.002). Those are "common extras", hidden until asked for. Direct links are always shown.
export const LIFT_MIN = 1.05

// "Finish as a workflow" shows only when the deck already has at least half of a template build's
// entity types, and at least 3 of them. Below that, a sampler and a distribution match most templates
// (MonteCarlo + Uniform scores 0.2-0.25 against three), which says nothing about the user's goal.
export const TEMPLATE_MIN_SCORE = 0.5
export const TEMPLATE_MIN_MATCHED = 3
// other templates within this much of the best one are listed too, rather than picking one at random
export const TEMPLATE_TIE = 0.1

// Who holds the reference that wires a new companion:
//   anchor: the anchor references it (uses: MonteCarlo -> <distribution>Uniform</distribution>)
//   new:    it references the anchor (usedBy: a MultiRun whose <Sampler> is the MonteCarlo)
//   step:   a Step that already wires the anchor references it (cooccurs with a typical Step role:
//           the PointSet is the Input of the MultiRun whose Sampler is the MonteCarlo)
//   null:   no wire; the companion is only added to the deck
export interface CompanionWiring { holder: 'anchor' | 'new' | 'step' | null; role: string | null; step?: string; anchorRole?: string }
export function wiringFor(s: CompanionSuggestion): CompanionWiring {
  if (s.relation === 'uses' && s.port) return { holder: 'anchor', role: s.port }
  if (s.relation === 'usedBy' && s.port) return { holder: 'new', role: s.port }
  if (s.relation === 'cooccurs' && s.via) return { holder: 'step', role: s.via.role, step: s.via.step, anchorRole: s.via.anchorRole }
  return { holder: null, role: null }
}

export const isExtra = (s: CompanionSuggestion) => s.relation === 'cooccurs' && (s.lift === null || s.lift < LIFT_MIN)

// direct links first, then co-occurring types; extras split out (server order kept within each)
export function splitSuggestions(list: CompanionSuggestion[]): { main: CompanionSuggestion[]; extras: CompanionSuggestion[] } {
  return { main: list.filter(s => !isExtra(s)), extras: list.filter(isExtra) }
}

// The suggestions the anchor does not already have: a link it already makes in that role (a snippet's
// <Sampler>mc</Sampler>, resolved or waiting for Create it) or a link something already makes to it in
// that role is not suggested again. Co-occurring kinds the deck has are dropped by the server.
export function unsatisfied(list: CompanionSuggestion[], anchorId: string, refs: { from: string; to: string | null; role: string }[]): CompanionSuggestion[] {
  return list.filter(s => {
    if (s.relation === 'uses' && s.port) return !refs.some(r => r.from === anchorId && r.role === s.port)
    if (s.relation === 'usedBy' && s.port) return !refs.some(r => r.to === anchorId && r.role === s.port)
    return true
  })
}

// How a type reads in a sentence: "MultiRun Step", "Uniform distribution", "PointSet", "MSR ROM"
const NOUN: Record<string, string> = {
  Steps: 'Step', Samplers: 'sampler', Optimizers: 'optimizer', Models: 'model', Distributions: 'distribution',
  Functions: 'function', Metrics: 'metric', Files: 'file', Databases: 'database',
}
export function kindLabel(k: Pick<CompanionKind, 'block' | 'type'> & { subType?: string | null }): string {
  if (k.subType) return k.type === 'ROM' ? `${k.subType} ROM` : `${k.type} (${k.subType})`
  const noun = NOUN[k.block]
  if (!noun || k.type.toLowerCase().endsWith(noun.toLowerCase())) return k.type
  return `${k.type} ${noun}`
}

// what the new entity does with the anchor (it references the anchor in this role)
const USED_BY: Record<string, string> = {
  Sampler: 'that samples it', Optimizer: 'that runs it', Model: 'that runs it', Input: 'that reads it',
  Output: 'that writes it', SolutionExport: 'that writes its solution to it', source: 'that shows it',
  distribution: 'that samples from it', Function: 'that calls it', ROM: 'that uses it as its ROM',
  TargetEvaluation: 'that collects its runs in it', Restart: 'that restarts from it', Metric: 'that measures with it',
}
// what the anchor does with the new entity (the anchor references it in this role)
const USES: Record<string, string> = {
  distribution: 'it uses', Input: 'it reads', Output: 'it writes', Model: 'it runs', Sampler: 'that drives it',
  Optimizer: 'that drives it', source: 'it shows', SolutionExport: 'it writes its solution to', Function: 'it calls',
  TargetEvaluation: 'it collects runs in', ROM: 'it uses as its ROM', Restart: 'it restarts from', Metric: 'it measures with',
}
export function phrase(s: CompanionSuggestion, kind: Pick<CompanionKind, 'block' | 'type'> & { subType?: string | null } = s): string {
  const label = kindLabel(kind)
  if (s.relation === 'usedBy') return `${label} ${(s.port && USED_BY[s.port]) || (s.port ? `that uses it as ${s.port}` : 'that uses it')}`
  if (s.relation === 'uses') return `${label} ${(s.port && USES[s.port]) || (s.port ? `it uses as ${s.port}` : 'it uses')}`
  return `${label} in the same deck`
}

// the extra line for a co-occurring type that usually plays a Step role next to the anchor
export function viaPhrase(s: CompanionSuggestion): string | null {
  if (s.relation !== 'cooccurs' || !s.via) return null
  return `usually the ${s.via.role} of a ${s.via.step} that has it as ${s.via.anchorRole}`
}

const article = (word: string) => (/^[aeiou]/i.test(word) ? 'an' : 'a')
export const percent = (share: number) => (share > 0 && share < 0.01 ? '<1%' : `${Math.round(share * 100)}%`)
// "in 85% of 418 RAVEN decks with a MonteCarlo"; for a role several types fill, the role's share first,
// then this type's: "in 89% of 418 RAVEN decks with a MonteCarlo (Uniform: 51%)"
export function shareText(s: Pick<CompanionSuggestion, 'share' | 'of'> & { roleShare?: number },
  anchorType: string, kind?: KindLike & { share?: number }): string {
  const role = s.roleShare ?? s.share
  const own = kind?.share ?? s.share
  const base = `in ${percent(role)} of ${s.of} RAVEN deck${s.of === 1 ? '' : 's'} with ${article(anchorType)} ${anchorType}`
  return kind && Math.round(role * 100) !== Math.round(own * 100) ? `${base} (${kind.subType ?? kind.type}: ${percent(own)})` : base
}

// What a suggestion can be added as, the default first. A type seen with several subTypes comes back
// with subType null (its share covers them all). When its subTypes cover most of its decks, RAVEN wants
// one (a ROM): they replace the bare type, most common first. When they are rare (an ExternalModel is
// almost always written without one), the bare type stays first and the subTypes follow.
export function companionOptions(s: CompanionSuggestion): (CompanionKind & { share: number })[] {
  const self = { block: s.block, type: s.type, subType: s.subType, share: s.share }
  const subTypes = s.subType == null ? s.alternatives.filter(a => a.block === s.block && a.type === s.type && a.subType) : []
  const others = s.alternatives.filter(a => !subTypes.includes(a))
  const covered = subTypes.reduce((sum, a) => sum + a.share, 0)
  if (!subTypes.length) return [self, ...s.alternatives]
  return covered >= 0.5 * s.share ? [...subTypes, ...others] : [self, ...subTypes, ...others]
}

// one cache entry per anchor kind and set of entity kinds in the deck (names and wiring do not matter
// to the server, which only drops suggestions whose kind the deck already has)
type KindLike = { block: string; type: string; subType?: string | null }
const kindKey = (k: KindLike) => `${k.block}/${k.type}/${k.subType ?? ''}`
export function kindSetKey(entities: KindLike[]): string {
  return [...new Set(entities.map(kindKey))].sort().join(',')
}
export function suggestionKey(anchor: KindLike, entities: KindLike[]): string {
  return `${kindKey(anchor)}|${kindSetKey(entities)}`
}

// The templates worth offering: the best match and any close to it, each above the threshold. A
// complete template deck (nothing missing) has nothing to finish.
export function templateOffers(matches: CompanionTemplateMatch[], max = 3): CompanionTemplateMatch[] {
  const ok = matches.filter(m => m.score >= TEMPLATE_MIN_SCORE && m.matched >= TEMPLATE_MIN_MATCHED && m.missing.length > 0)
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
  if (!ok.length) return []
  return ok.filter(m => m.score >= ok[0].score - TEMPLATE_TIE).slice(0, max)
}

// The form answers a template match pre-fills: only choice fields, and only values the field offers.
export function prefillAnswers(info: WorkflowInfo, prefill: Record<string, string> | undefined): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [name, value] of Object.entries(prefill ?? {})) {
    const f = info.fields.find(x => x.name === name)
    if (f?.kind === 'choice' && (f.choices ?? []).some(c => c.value === value)) out[name] = value
  }
  return out
}

// Where a companion lands: beside the anchor, on the side the data flows (right when the anchor feeds
// it), in the first free slot. Null when the anchor has no position yet (the automatic layout places it).
type Pos = { x: number; y: number }
export function spotNear(layout: Record<string, Pos>, anchorId: string, right: boolean, width = NODE_W): Pos | null {
  const p = layout[anchorId]
  if (!p) return null
  const x = p.x + (right ? width + 110 : -(width + 110))
  const taken = (y: number) => Object.values(layout).some(q => Math.abs(q.x - x) < width && Math.abs(q.y - y) < 90)
  let y = p.y
  for (let k = 1; taken(y) && k < 40; k++) y = p.y + (k % 2 ? 1 : -1) * Math.ceil(k / 2) * 100
  return { x, y }
}

// "Create it as:" choices, most used first. The share of each type is how often RAVEN's decks with the
// referencing entity's kind fill this role with it (the `uses` suggestion for the role: its head type and
// alternatives). The most common `max` with a share lead; the rest follow alphabetically behind "more".
// Without data (none loaded, or the role never seen) every choice is in `rest`, alphabetically.
type Choice = { block: string; type: string }
export function rankChoices<T extends Choice>(choices: T[], role: string, suggestions: CompanionSuggestion[] | null, max = 6):
  { top: (T & { share: number })[]; rest: T[]; of: number | null } {
  const share = new Map<string, number>()
  const key = (k: Choice) => `${k.block}/${k.type}`
  let of: number | null = null
  for (const s of suggestions ?? []) {
    if (s.relation !== 'uses' || s.port !== role) continue
    of = s.of
    for (const k of [s, ...s.alternatives]) share.set(key(k), Math.max(share.get(key(k)) ?? 0, k.share))
  }
  const alpha = (a: T, b: T) => a.block.localeCompare(b.block) || a.type.localeCompare(b.type)
  const top = choices.filter(c => (share.get(key(c)) ?? 0) > 0)
    .map(c => ({ ...c, share: share.get(key(c))! }))
    .sort((a, b) => b.share - a.share || alpha(a, b))
    .slice(0, max)
  const picked = new Set(top.map(key))
  return { top, rest: choices.filter(c => !picked.has(key(c))).sort(alpha), of: top.length ? of : null }
}

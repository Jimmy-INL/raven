import { describe, expect, it, vi } from 'vitest'
import { JSDOM } from 'jsdom'
import type { CompanionSuggestion, CompanionTemplateMatch, WorkflowInfo } from './api'
import type { NodeSpec } from './types'

const specOf = (type: string): NodeSpec => ({
  name: type, description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [{ name: 'name', required: true, default: null, description: '', type: 'string', xmlType: 'xsd:string', enum: null }],
  children: [],
})
vi.mock('./api', () => ({
  api: { entity: vi.fn(async (_block: string, type: string) => specOf(type)), blocks: vi.fn(async () => ({})) },
}))

import {
  companionOptions, isExtra, kindLabel, LIFT_MIN, phrase, prefillAnswers, rankChoices, shareText, splitSuggestions, spotNear, suggestionKey,
  TEMPLATE_MIN_SCORE, templateOffers, unsatisfied, viaPhrase, wiringFor,
} from './companions'
import { applyCompanions } from './companionActions'
import { parseXML, toXML } from './deck'
import { entitiesOf, refsOf, sequenceOf } from './graph'

globalThis.DOMParser = new JSDOM().window.DOMParser

const sug = (over: Partial<CompanionSuggestion>): CompanionSuggestion => ({
  block: 'DataObjects', type: 'PointSet', subType: null, relation: 'cooccurs', port: null, share: 0.5, decks: 209, of: 418,
  roleShare: over.roleShare ?? over.share ?? 0.5, roleDecks: over.roleDecks ?? over.decks ?? 209,
  examples: ['tests/framework/user_guide/a.xml'], alternatives: [], templates: [], via: null, lift: 1.3, ...over,
})
const multiRun = sug({ block: 'Steps', type: 'MultiRun', relation: 'usedBy', port: 'Sampler', share: 0.8469, decks: 354, lift: null })
const uniform = sug({ block: 'Distributions', type: 'Uniform', relation: 'uses', port: 'distribution', share: 0.8876, decks: 371, lift: null,
  alternatives: [{ block: 'Distributions', type: 'Normal', subType: null, share: 0.3, decks: 125 }] })
const pointSet = sug({ relation: 'cooccurs', port: 'Input', lift: 1.062, share: 0.9737, decks: 407,
  via: { step: 'MultiRun', anchorRole: 'Sampler', role: 'Input', share: 0.744 } })
const print = sug({ block: 'OutStreams', type: 'Print', lift: 1.002, share: 0.9498 })
const ioStep = sug({ block: 'Steps', type: 'IOStep', lift: 0.86 })

describe('wiring direction', () => {
  it('uses: the anchor holds the reference', () => {
    expect(wiringFor(uniform)).toEqual({ holder: 'anchor', role: 'distribution' })
  })
  it('usedBy: the new entity holds the reference', () => {
    expect(wiringFor(multiRun)).toEqual({ holder: 'new', role: 'Sampler' })
  })
  it('cooccurs with a typical Step role: the Step that wires the anchor holds it', () => {
    expect(wiringFor(pointSet)).toEqual({ holder: 'step', role: 'Input', step: 'MultiRun', anchorRole: 'Sampler' })
  })
  it('cooccurs without one, or a link with no port: no wire', () => {
    expect(wiringFor(print).holder).toBeNull()
    expect(wiringFor({ ...uniform, port: null }).holder).toBeNull()
  })
})

describe('hint after an insert', () => {
  it('does not suggest a link the new block already makes, or one already made to it', () => {
    const list = [multiRun, uniform, pointSet]
    // a snippet MonteCarlo with its <distribution> written, not yet used by any Step
    const own = [{ from: 'mc', to: null, role: 'distribution' }]
    expect(unsatisfied(list, 'mc', own)).toEqual([multiRun, pointSet])
    // a Step already samples with it
    expect(unsatisfied(list, 'mc', [...own, { from: 'step', to: 'mc', role: 'Sampler' }])).toEqual([pointSet])
    expect(unsatisfied(list, 'mc', [])).toEqual(list)
  })
})

describe('common extras (lift filter)', () => {
  it('hides co-occurring types whose lift is within 5% of 1, or unknown', () => {
    expect(LIFT_MIN).toBe(1.05)
    expect(isExtra(print)).toBe(true)
    expect(isExtra(ioStep)).toBe(true)
    expect(isExtra({ ...print, lift: null })).toBe(true)
    expect(isExtra(pointSet)).toBe(false)
  })
  it('never hides a direct link, whatever its lift', () => {
    expect(isExtra({ ...uniform, lift: 0.5 })).toBe(false)
    expect(isExtra({ ...multiRun, lift: 0.5 })).toBe(false)
  })
  it('splits a list keeping the server order', () => {
    const { main, extras } = splitSuggestions([pointSet, print, uniform, multiRun, ioStep])
    expect(main.map(s => s.type)).toEqual(['PointSet', 'Uniform', 'MultiRun'])
    expect(extras.map(s => s.type)).toEqual(['Print', 'IOStep'])
  })
})

describe('phrasing', () => {
  it('names a kind as a reader would', () => {
    expect(kindLabel({ block: 'Steps', type: 'MultiRun' })).toBe('MultiRun Step')
    expect(kindLabel({ block: 'Distributions', type: 'Uniform' })).toBe('Uniform distribution')
    expect(kindLabel({ block: 'DataObjects', type: 'PointSet' })).toBe('PointSet')
    expect(kindLabel({ block: 'Models', type: 'ExternalModel' })).toBe('ExternalModel')
    expect(kindLabel({ block: 'Models', type: 'ROM', subType: 'MSR' })).toBe('MSR ROM')
  })
  it('says what the companion does with the anchor, per relation', () => {
    expect(phrase(multiRun)).toBe('MultiRun Step that samples it')
    expect(phrase(uniform)).toBe('Uniform distribution it uses')
    expect(phrase(pointSet)).toBe('PointSet in the same deck')
    expect(phrase(uniform, { block: 'Distributions', type: 'Normal' })).toBe('Normal distribution it uses')
    expect(phrase(sug({ relation: 'usedBy', port: 'Weird' }))).toBe('PointSet that uses it as Weird')
  })
  it('quotes the measured share, never a rounded-up certainty', () => {
    expect(shareText(multiRun, 'MonteCarlo')).toBe('in 85% of 418 RAVEN decks with a MonteCarlo')
    expect(shareText({ share: 0.004, of: 1 }, 'ExternalModel')).toBe('in <1% of 1 RAVEN deck with an ExternalModel')
  })
  it('explains the Step role a co-occurring type usually plays', () => {
    expect(viaPhrase(pointSet)).toBe('usually the Input of a MultiRun that has it as Sampler')
    expect(viaPhrase(uniform)).toBeNull()
  })
  it('caches by anchor kind and the set of kinds in the deck, not by order or names', () => {
    const a = suggestionKey({ block: 'Samplers', type: 'MonteCarlo' }, [{ block: 'Samplers', type: 'MonteCarlo' }, { block: 'Distributions', type: 'Uniform' }])
    const b = suggestionKey({ block: 'Samplers', type: 'MonteCarlo', subType: null },
      [{ block: 'Distributions', type: 'Uniform' }, { block: 'Samplers', type: 'MonteCarlo' }, { block: 'Distributions', type: 'Uniform' }])
    expect(a).toBe(b)
    expect(suggestionKey({ block: 'Samplers', type: 'Grid' }, [])).not.toBe(a)
  })
})

describe('template threshold', () => {
  const m = (id: string, score: number, matched: number, missing = 1): CompanionTemplateMatch => ({
    id, title: id, score, matched, total: Math.round(matched / score), prefill: {},
    missing: Array.from({ length: missing }, () => ({ block: 'Models', type: 'ExternalModel', subType: null })),
  })
  it('offers nothing below half of a template, or with fewer than 3 parts', () => {
    expect(TEMPLATE_MIN_SCORE).toBe(0.5)
    expect(templateOffers([m('designOfExperiments', 0.375, 3), m('geneticAlgorithm', 0.333, 3)])).toEqual([])
    expect(templateOffers([m('tiny', 0.67, 2)])).toEqual([])
  })
  it('offers the best match and the ones close to it', () => {
    const out = templateOffers([m('sensitivity', 0.5, 5), m('geneticAlgorithm', 0.5556, 5), m('uncertaintyPropagation', 0.5, 5), m('clustering', 0.3, 3)])
    expect(out.map(x => x.id)).toEqual(['geneticAlgorithm', 'sensitivity', 'uncertaintyPropagation'])
  })
  it('a complete template deck has nothing to finish', () => {
    expect(templateOffers([m('designOfExperiments', 1, 8, 0)])).toEqual([])
  })
  it('pre-fills only choice fields, with values they offer', () => {
    const info = {
      id: 'designOfExperiments', fields: [
        { name: 'sampling', label: 'Sampling', kind: 'choice', default: 'Grid', help: '', required: true,
          choices: [{ value: 'Grid', label: 'Grid' }, { value: 'MonteCarlo', label: 'Monte Carlo' }] },
        { name: 'samples', label: 'Samples', kind: 'int', default: 10, help: '', required: true },
      ],
    } as unknown as WorkflowInfo
    expect(prefillAnswers(info, { sampling: 'MonteCarlo', samples: '5', other: 'x' })).toEqual({ sampling: 'MonteCarlo' })
    expect(prefillAnswers(info, { sampling: 'Sobol' })).toEqual({})
    expect(prefillAnswers(info, undefined)).toEqual({})
  })
})

describe('adding companions to a deck', () => {
  const deckXML = `<Simulation>
    <RunInfo><WorkingDir>work</WorkingDir><Sequence></Sequence></RunInfo>
    <Samplers><MonteCarlo name="mc"><samplerInit><limit>10</limit></samplerInit></MonteCarlo></Samplers>
  </Simulation>`
  it('wires each relation the right way, in one pass, and places them beside the anchor', async () => {
    const deck = parseXML(deckXML)
    const mc = entitiesOf(deck).find(e => e.name === 'mc')!
    const layout = { [mc.id]: { x: 0, y: 0 } }
    const out = await applyCompanions(deck, layout, mc.id, [{ s: pointSet }, { s: multiRun }, { s: uniform, kind: uniform.alternatives[0] }])
    const ents = entitiesOf(out.deck)
    const step = ents.find(e => e.type === 'MultiRun')!
    const dist = ents.find(e => e.type === 'Normal')!
    const ps = ents.find(e => e.type === 'PointSet')!
    const refs = refsOf(out.deck)
    // usedBy: the MultiRun's Sampler is the MonteCarlo
    expect(refs.some(r => r.from === step.id && r.role === 'Sampler' && r.to === mc.id)).toBe(true)
    // uses: the MonteCarlo's variable points at the (alternative) distribution
    expect(refs.some(r => r.from === mc.id && r.role === 'distribution' && r.to === dist.id)).toBe(true)
    // cooccurs via the Step: the PointSet is the Input of the MultiRun created in the same batch
    expect(refs.some(r => r.from === step.id && r.role === 'Input' && r.to === ps.id)).toBe(true)
    expect(sequenceOf(out.deck)).toContain(step.name)
    expect(toXML(out.deck)).toContain(`<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>`)
    // data flows distribution -> sampler -> step: the distribution lands left, the Step right
    expect(out.layout[dist.id].x).toBeLessThan(0)
    expect(out.layout[step.id].x).toBeGreaterThan(0)
    // the PointSet is read by the Step, so it sits left of the Step
    expect(out.layout[ps.id].x).toBeLessThan(out.layout[step.id].x)
    expect(out.created).toHaveLength(3)
  })
  it('adds a type with no wiring as a plain entity', async () => {
    const deck = parseXML(deckXML)
    const mc = entitiesOf(deck).find(e => e.name === 'mc')!
    const out = await applyCompanions(deck, {}, mc.id, [{ s: print }])
    expect(entitiesOf(out.deck).some(e => e.type === 'Print')).toBe(true)
    expect(refsOf(out.deck).filter(r => r.to === mc.id)).toHaveLength(0)
    expect(out.layout).toEqual({})
  })
  it('finds a free slot beside the anchor', () => {
    const at = spotNear({ a: { x: 0, y: 0 }, b: { x: 342, y: 0 } }, 'a', true)
    expect(at).toEqual({ x: 342, y: 100 })
    expect(spotNear({}, 'a', true)).toBeNull()
  })
})

describe('type-level suggestions', () => {
  const rom = sug({ block: 'Models', type: 'ROM', subType: null, share: 0.474, decks: 198, port: 'Model',
    alternatives: [{ block: 'Models', type: 'ROM', subType: 'MSR', share: 0.17, decks: 71 },
      { block: 'Models', type: 'ROM', subType: 'ARMA', share: 0.14, decks: 58 },
      { block: 'Models', type: 'ExternalModel', subType: null, share: 0.72, decks: 301 }] })
  it('offers the subTypes first when they cover most of its decks (a ROM)', () => {
    const opts = companionOptions(rom)
    expect(opts.map(o => o.subType ?? o.type)).toEqual(['MSR', 'ARMA', 'ExternalModel'])
  })
  it('keeps the bare type first when its subTypes are rare (an ExternalModel, not a pickledModel)', () => {
    const ext = sug({ block: 'Models', type: 'ExternalModel', subType: null, share: 1, decks: 720, of: 720, port: 'Model',
      alternatives: [{ block: 'Models', type: 'ExternalModel', subType: 'pickledModel', share: 0.003, decks: 2 }] })
    expect(companionOptions(ext).map(o => o.subType ?? o.type)).toEqual(['ExternalModel', 'pickledModel'])
  })
  it('keeps the suggestion itself first when it names one subType or none is needed', () => {
    expect(companionOptions(uniform)[0].type).toBe('Uniform')
  })
  it('says the role share and, when it differs, the picked type share', () => {
    const u = sug({ ...uniform, share: 0.512, decks: 214, roleShare: 0.888, roleDecks: 371 })
    expect(shareText(u, 'MonteCarlo', { block: 'Distributions', type: 'Uniform' })).toBe('in 89% of 418 RAVEN decks with a MonteCarlo (Uniform: 51%)')
    expect(shareText(u, 'MonteCarlo', { block: 'Distributions', type: 'Normal', share: 0.22 })).toBe('in 89% of 418 RAVEN decks with a MonteCarlo (Normal: 22%)')
    expect(shareText(multiRun, 'MonteCarlo', { block: 'Steps', type: 'MultiRun' })).toBe('in 85% of 418 RAVEN decks with a MonteCarlo')
  })
})

describe('"Create it as:" order', () => {
  const samplers = ['AdaptiveSobol', 'CustomSampler', 'Grid', 'LimitSurfaceSearch', 'MonteCarlo', 'Sobol', 'SparseGridCollocation', 'Stratified']
    .map(type => ({ block: 'Samplers', type }))
  const sampler = sug({ block: 'Samplers', type: 'MonteCarlo', relation: 'uses', port: 'Sampler', share: 0.4917, of: 720, lift: null,
    alternatives: [['Grid', 0.2764], ['SparseGridCollocation', 0.05], ['Stratified', 0.0347], ['CustomSampler', 0.0319], ['LimitSurfaceSearch', 0.0306], ['Sobol', 0.0208]]
      .map(([type, share]) => ({ block: 'Samplers', type: type as string, subType: null, share: share as number, decks: 1 })) })

  it('puts the types RAVEN\'s decks use most in that role first, with their share, the rest alphabetically after', () => {
    const r = rankChoices(samplers, 'Sampler', [multiRun, sampler])
    expect(r.top.map(c => `${c.type} ${Math.round(c.share * 100)}%`)).toEqual(
      ['MonteCarlo 49%', 'Grid 28%', 'SparseGridCollocation 5%', 'Stratified 3%', 'CustomSampler 3%', 'LimitSurfaceSearch 3%'])
    expect(r.rest.map(c => c.type)).toEqual(['AdaptiveSobol', 'Sobol'])
    expect(r.of).toBe(720)
  })

  it('reads only the suggestion for the reference\'s own role', () => {
    const dists = [{ block: 'Distributions', type: 'Beta' }, { block: 'Distributions', type: 'Normal' }, { block: 'Distributions', type: 'Uniform' }]
    const r = rankChoices(dists, 'distribution', [pointSet, uniform], 4)
    expect(r.top.map(c => c.type)).toEqual(['Uniform', 'Normal'])
    expect(r.rest.map(c => c.type)).toEqual(['Beta'])
    expect(rankChoices(dists, 'Sampler', [uniform]).top).toEqual([])
  })

  it('falls back to alphabetical when there is no data', () => {
    const shuffled = [samplers[4], samplers[0], samplers[2]]
    for (const data of [null, []]) {
      const r = rankChoices(shuffled, 'Sampler', data)
      expect(r.top).toEqual([])
      expect(r.rest.map(c => c.type)).toEqual(['AdaptiveSobol', 'Grid', 'MonteCarlo'])
      expect(r.of).toBeNull()
    }
  })
})

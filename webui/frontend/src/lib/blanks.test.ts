import { describe, expect, it } from 'vitest'
import { makeNode } from './deck'
import { blanksOf, blanksOfDeck, stepBlank, type DeckSpecs } from './blanks'
import type { NodeSpec } from './types'

const leaf = (name: string, minOccurs = 0): NodeSpec => ({
  name, description: '', contentType: { type: 'StringType', xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [], children: [], minOccurs, maxOccurs: 1,
})
const runInfo: NodeSpec = {
  name: 'RunInfo', description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [], children: [leaf('WorkingDir', 1), leaf('Sequence', 1), leaf('batchSize')],
}
const sampler: NodeSpec = {
  name: 'MonteCarlo', description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [{ name: 'name', required: true, default: null, description: '', type: 'string', xmlType: 'xsd:string', enum: null }],
  children: [{ ...leaf('samplerInit', 1), contentType: { type: null, xmlType: null, enum: null }, children: [leaf('limit', 1)] }],
}

describe('places to fill', () => {
  it('finds empty leaves that are present, and required children that are missing', () => {
    const node = makeNode('RunInfo', {}, '', [makeNode('WorkingDir', {}, ''), makeNode('batchSize', {}, '4')])
    expect(blanksOf(node, runInfo).map(b => [b.kind, b.path])).toEqual([['child', 'Sequence'], ['text', 'WorkingDir']])
  })
  it('walks into children and names the path', () => {
    const node = makeNode('MonteCarlo', { name: '' }, '', [makeNode('samplerInit', {}, '', [makeNode('limit', {}, '')])])
    expect(blanksOf(node, sampler).map(b => b.path)).toEqual(['@name', 'samplerInit / limit'])
  })
  it('flags an empty list node such as a variable group', () => {
    const group: NodeSpec = { ...leaf('Group'), contentType: { type: 'StringListType', xmlType: null, enum: null } }
    expect(blanksOf(makeNode('Group', { name: 'g' }, ''), group).map(b => [b.kind, b.name])).toEqual([['text', 'Group']])
    expect(blanksOf(makeNode('Group', { name: 'g' }, 'x,y'), group)).toEqual([])
  })
  it('accepts what RAVEN reads as given when empty: subType, a Files type, a flag node', () => {
    const model: NodeSpec = { ...sampler, name: 'ExternalModel', children: [{ ...leaf('Strict'), contentType: { type: null, xmlType: null, enum: null } }],
      attributes: [...sampler.attributes, { ...sampler.attributes[0], name: 'subType' }] }
    expect(blanksOf(makeNode('ExternalModel', { name: 'm', subType: '' }, '', [makeNode('Strict')]), model)).toEqual([])
    expect(blanksOf(makeNode('ExternalModel', { name: 'm' }, ''), model).map(b => b.path)).toEqual(['@subType'])
    const ref: NodeSpec = { ...leaf('Input'), attributes: ['class', 'type'].map(name => ({ ...sampler.attributes[0], name })) }
    expect(blanksOf(makeNode('Input', { class: 'Files', type: '' }, 'f'), ref)).toEqual([])
    expect(blanksOf(makeNode('Input', { class: 'DataObjects', type: '' }, 'd'), ref).map(b => b.path)).toEqual(['@type'])
  })
  it('is empty when everything is filled', () => {
    const node = makeNode('MonteCarlo', { name: 'mc' }, '', [makeNode('samplerInit', {}, '', [makeNode('limit', {}, '10')])])
    expect(blanksOf(node, sampler)).toEqual([])
  })
})

describe('blanks across the deck', () => {
  const step: NodeSpec = { ...leaf('MultiRun'), contentType: { type: null, xmlType: null, enum: null },
    attributes: sampler.attributes, children: [leaf('Input', 1)] }
  const specs: DeckSpecs = {
    section: tag => (tag === 'RunInfo' ? runInfo : undefined),
    entity: (block, type) => (block === 'Samplers' && type === 'MonteCarlo' ? sampler : block === 'Steps' ? step : undefined),
  }
  // blocks written out of Outline order on purpose: Samplers before Steps, RunInfo last
  const deckOf = (mc: string, limit: string, workingDir: string, input: string) => makeNode('Simulation', {}, '', [
    makeNode('Samplers', {}, '', [makeNode('MonteCarlo', { name: mc }, '', [makeNode('samplerInit', {}, '', [makeNode('limit', {}, limit)])])]),
    makeNode('Steps', {}, '', [makeNode('MultiRun', { name: 'run' }, '', input ? [makeNode('Input', {}, input)] : [])]),
    makeNode('RunInfo', {}, '', [makeNode('WorkingDir', {}, workingDir), makeNode('Sequence', {}, 'run')]),
  ])

  it('lists blanks in Outline order: sections, then Steps, then the other blocks', () => {
    const blanks = blanksOfDeck(deckOf('', '', '', ''), specs)
    expect(blanks.map(b => `${b.label}:${b.path}`)).toEqual(['RunInfo:WorkingDir', 'run:Input', 'MonteCarlo:@name', 'MonteCarlo:samplerInit / limit'])
    expect(new Set(blanks.map(b => b.key)).size).toBe(blanks.length)
  })
  it('is empty for a finished deck', () => {
    expect(blanksOfDeck(deckOf('mc', '10', '.', 'x'), specs)).toEqual([])
  })
  it('steps forward and back, and cycles at both ends', () => {
    const blanks = blanksOfDeck(deckOf('', '', '', ''), specs)
    expect(stepBlank(blanks, null, 1)).toBe(0)
    expect(stepBlank(blanks, null, -1)).toBe(3)
    const at = (i: number) => ({ key: blanks[i].key, index: i, entityId: blanks[i].entityId })
    expect(stepBlank(blanks, at(0), 1)).toBe(1)
    expect(stepBlank(blanks, at(3), 1)).toBe(0)
    expect(stepBlank(blanks, at(0), -1)).toBe(3)
    expect(stepBlank([], null, 1)).toBe(-1)
  })
  it('goes on to the next blank after the current one is filled', () => {
    const before = blanksOfDeck(deckOf('', '', '', ''), specs)
    const after = blanksOfDeck(deckOf('', '', '', 'x'), specs)   // the Step's Input (index 1) was filled
    const last = { key: before[1].key, index: 1, entityId: before[1].entityId }
    expect(after[stepBlank(after, last, 1)].path).toBe('@name')
    expect(after[stepBlank(after, last, -1)].path).toBe('WorkingDir')
  })
  it('starts from the entity the user selected in between', () => {
    const blanks = blanksOfDeck(deckOf('', '', '', ''), specs)
    const mc = blanks[2].entityId
    const last = { key: blanks[0].key, index: 0, entityId: blanks[0].entityId }
    expect(stepBlank(blanks, last, 1, mc)).toBe(2)
    expect(stepBlank(blanks, last, -1, mc)).toBe(3)
  })
})

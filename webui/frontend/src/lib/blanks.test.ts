import { describe, expect, it } from 'vitest'
import { makeNode } from './deck'
import { blanksOf } from './blanks'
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
  it('is empty when everything is filled', () => {
    const node = makeNode('MonteCarlo', { name: 'mc' }, '', [makeNode('samplerInit', {}, '', [makeNode('limit', {}, '10')])])
    expect(blanksOf(node, sampler)).toEqual([])
  })
})

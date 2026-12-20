import { describe, expect, it } from 'vitest'
import { makeNode } from './deck'
import { missingFields } from './issues'
import type { NodeSpec } from './types'

const attr = (name: string) => ({ name, required: true }) as unknown as NodeSpec['attributes'][number]
const ref = { name: 'Output', attributes: [attr('class'), attr('type')], children: [], contentType: { type: 'string' } } as unknown as NodeSpec
const step = { name: 'IOStep', attributes: [], children: [ref], contentType: {} } as unknown as NodeSpec

describe('required fields', () => {
  it('accepts the empty type of a Files reference, not of other references', () => {
    const files = makeNode('IOStep', {}, '', [makeNode('Output', { class: 'Files', type: '' }, 'surrogateFile')])
    expect(missingFields(files, step)).toEqual([])
    const data = makeNode('IOStep', {}, '', [makeNode('Output', { class: 'DataObjects', type: '' }, 'samples')])
    expect(missingFields(data, step).map(m => m.field)).toEqual(['Output / type'])
  })
})

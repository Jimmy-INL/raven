// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'
import { makeNode, missingRequired, parseXML, removeNode, scaffold, toXML, updateNode } from './deck'
import type { NodeSpec } from './types'

const spec: NodeSpec = {
  name: 'MonteCarlo', description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [{ name: 'name', required: true, default: null, description: '', type: 'string', xmlType: 'xsd:string', enum: null }],
  children: [{ name: 'samplerInit', description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
    attributes: [], children: [], minOccurs: 1, maxOccurs: 1 }],
}

describe('deck model', () => {
  it('keeps a deliberate blank value and drops layout whitespace', () => {
    const d = parseXML('<Plot><title><text> </text></title><Input>\n    </Input></Plot>')
    expect(toXML(d)).toContain('<text> </text>')
    expect(toXML(d)).toContain('<Input/>')
  })
  it('serializes nested nodes and escapes values', () => {
    const n = makeNode('A', { x: 'a"b' }, '', [makeNode('B', {}, '1 < 2')])
    expect(toXML(n)).toBe('<A x="a&quot;b">\n  <B>1 &lt; 2</B>\n</A>')
  })
  it('scaffolds required attributes and children', () => {
    const n = scaffold(spec)
    expect(n.attrs).toHaveProperty('name')
    expect(n.children.map(c => c.tag)).toEqual(['samplerInit'])
  })
  it('reports missing required fields', () => {
    expect(missingRequired(makeNode('MonteCarlo'), spec)).toEqual(['@name', '<samplerInit>'])
  })
  it('updates and removes immutably', () => {
    const child = makeNode('B')
    const root = makeNode('A', {}, '', [child])
    const next = updateNode(root, child.id, n => ({ ...n, text: 'x' }))
    expect(root.children[0].text).toBe('')
    expect(next.children[0].text).toBe('x')
    expect(removeNode(next, child.id).children).toHaveLength(0)
  })
})

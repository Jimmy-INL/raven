// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'
import { partGroups, sanitizeSvg } from './SvgCard'

describe('plugin-drawn views', () => {
  it('strips anything that could run code', () => {
    const out = sanitizeSvg('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script>' +
      '<circle r="3" onclick="alert(2)" data-part="p1"/><a href="javascript:alert(3)"><text>x</text></a>' +
      '<foreignObject><div>y</div></foreignObject></svg>')
    expect(out).not.toMatch(/script|onclick|javascript:|foreignObject/)
    expect(out).toContain('data-part="p1"')
  })
  it('reports markup that does not parse instead of injecting it', () => {
    expect(sanitizeSvg('<svg><circle></svg')).toContain('does not parse')
  })
  it('maps every part to its group, across layers', () => {
    const g = partGroups([{ kind: 'svg', id: 'v', title: '', layers: [
      { id: 'a', title: '', svg: '<svg><circle data-part="dot:1" data-group="kind:A"/></svg>' },
      { id: 'b', title: '', svg: '<svg><rect data-part="cell:3:4" data-group="block:20"/></svg>' }] } as never])
    expect([...g]).toEqual([['dot:1', 'kind:A'], ['cell:3:4', 'block:20']])
  })
})

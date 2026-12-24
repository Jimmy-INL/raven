import { describe, expect, it } from 'vitest'
import { alignSeries, alignedToCsv, parseCsv, parseNumber, typeColumns } from './csv'

describe('parseCsv', () => {
  it('reads a plain RAVEN print with a trailing newline', () => {
    const t = parseCsv('x,y,ans\n0.1,2.0,3.5e-01\n0.2,3.0,4.0\n')
    expect(t.columns).toEqual(['x', 'y', 'ans'])
    expect(t.rows).toEqual([['0.1', '2.0', '3.5e-01'], ['0.2', '3.0', '4.0']])
  })
  it('handles quoted commas, newlines and doubled quotes', () => {
    const t = parseCsv('name,note\n"a, b","line1\nline2"\n"say ""hi""",x\n')
    expect(t.rows).toEqual([['a, b', 'line1\nline2'], ['say "hi"', 'x']])
  })
  it('handles CRLF, a BOM, blank lines, no final newline and empty last cell', () => {
    const t = parseCsv('\ufeff a , b \r\n1,2\r\n\r\n3,\r\n4,5')
    expect(t.columns).toEqual(['a', 'b'])
    expect(t.rows).toEqual([['1', '2'], ['3', ''], ['4', '5']])
  })
  it('returns no columns for empty text', () => {
    expect(parseCsv('')).toEqual({ columns: [], rows: [] })
    expect(parseCsv('\n\n')).toEqual({ columns: [], rows: [] })
  })
})

describe('parseNumber', () => {
  it('accepts the float formats RAVEN and numpy print', () => {
    expect(parseNumber('1')).toBe(1)
    expect(parseNumber(' -2.5 ')).toBe(-2.5)
    expect(parseNumber('.5')).toBe(0.5)
    expect(parseNumber('5.')).toBe(5)
    expect(parseNumber('1.000000e+00')).toBe(1)
    expect(parseNumber('1E-5')).toBe(1e-5)
    expect(parseNumber('1.5D+02')).toBe(150)
    expect(parseNumber('inf')).toBe(Infinity)
    expect(parseNumber('-Infinity')).toBe(-Infinity)
    expect(parseNumber('nan')).toBeNaN()
  })
  it('rejects text, empty, hex and booleans', () => {
    for (const s of ['', '  ', 'abc', '0x10', 'True', '1,2', '1e', 'e5', '--1']) expect(parseNumber(s)).toBeNull()
  })
})

describe('typeColumns', () => {
  const cols = typeColumns(parseCsv('x,label,blank,gappy,flag\n1,a,,1.0,True\n2,"b, c",,,False\n3,d,,nan,True\n'))
  const by = Object.fromEntries(cols.map(c => [c.name, c]))
  it('types numeric, text and empty columns', () => {
    expect(by.x.kind).toBe('numeric')
    expect(Array.from(by.x.values)).toEqual([1, 2, 3])
    expect(by.label.kind).toBe('text')
    expect(by.blank.kind).toBe('empty')
    expect(by.flag.kind).toBe('text')
  })
  it('keeps gaps in a numeric column as NaN and counts them', () => {
    expect(by.gappy.kind).toBe('numeric')
    expect(by.gappy.values[0]).toBe(1)
    expect(by.gappy.values[1]).toBeNaN()
    expect(by.gappy.values[2]).toBeNaN()
    expect(by.gappy.missing).toBe(2)
  })
  it('one stray word makes a column text', () => {
    const [c] = typeColumns(parseCsv('v\n1\n2\nfailed\n'))
    expect(c.kind).toBe('text')
  })
  it('a short row reads as missing cells', () => {
    const [, b] = typeColumns(parseCsv('a,b\n1,2\n3\n'))
    expect(b.kind).toBe('numeric')
    expect(b.missing).toBe(1)
  })
})

describe('alignSeries', () => {
  const f1 = { label: 'h_0.csv', columns: typeColumns(parseCsv('t,y\n2,20\n0,0\n1,10\n')) }
  const f2 = { label: 'h_1.csv', columns: typeColumns(parseCsv('t,y\n0.5,-1\n1,11\n')) }
  it('sorts by x and keeps one series per y column', () => {
    const a = alignSeries([f1], 't', ['y'])
    expect(a.x).toEqual([0, 1, 2])
    expect(a.series.map(s => s.label)).toEqual(['y'])
    expect(a.series[0].values).toEqual([0, 10, 20])
  })
  it('overlays files on one x array, null where a row is from the other file', () => {
    const a = alignSeries([f1, f2], 't', ['y'])
    expect(a.x).toEqual([0, 0.5, 1, 1, 2])
    expect(a.series.map(s => s.label)).toEqual(['h_0.csv: y', 'h_1.csv: y'])
    expect(a.series[0].values).toEqual([0, null, 10, null, 20])
    expect(a.series[1].values).toEqual([null, -1, null, 11, null])
  })
  it('drops what a log axis cannot show', () => {
    const lx = alignSeries([f1], 't', ['y'], { logX: true })
    expect(lx.x).toEqual([1, 2])
    expect(lx.dropped).toBe(1)
    const ly = alignSeries([f2], 't', ['y'], { logY: true })
    expect(ly.series[0].values).toEqual([null, 11])
    expect(ly.dropped).toBe(1)
  })
  it('exports what is shown', () => {
    expect(alignedToCsv(alignSeries([f1], 't', ['y']), 't', [f1])).toBe('t,y\n0,0\n1,10\n2,20\n')
    const both = alignedToCsv(alignSeries([f1, f2], 't', ['y'], { logY: true }), 't', [f1, f2])
    expect(both).toBe('file,t,y\nh_0.csv,1,10\nh_1.csv,1,11\nh_0.csv,2,20\n')
  })
})

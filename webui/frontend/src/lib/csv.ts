// CSV parsing and column typing for the quick-plot panel (Run > Outputs > Plot).
// Pure functions, no DOM: parse text, decide which columns are numeric, and line several files'
// columns up into the x-sorted arrays a chart wants.

export interface CsvTable { columns: string[]; rows: string[][] }
export type ColumnKind = 'numeric' | 'text' | 'empty'
export interface Column {
  name: string
  kind: ColumnKind
  /** numeric columns: one value per row, NaN where the cell is empty or nan */
  values: Float64Array
  /** cells that are empty (or nan in a numeric column) */
  missing: number
}

// RFC 4180 style: quoted fields may hold commas, newlines and doubled quotes; CRLF or LF;
// a leading BOM and blank lines are dropped. Header names are trimmed.
export function parseCsv(text: string): CsvTable {
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1)
  const out: string[][] = []
  let row: string[] = []
  let i = 0
  const n = text.length
  const endRow = () => {
    if (row.length > 1 || (row.length === 1 && row[0].trim() !== '')) out.push(row)
    row = []
  }
  while (i <= n) {
    if (i === n) { if (row.length) endRow(); break }
    let c = text.charCodeAt(i)
    if (c === 34) {                                   // quoted field
      let val = ''
      let j = i + 1
      for (;;) {
        const q = text.indexOf('"', j)
        if (q < 0) { val += text.slice(j); j = n; break }
        val += text.slice(j, q)
        if (text.charCodeAt(q + 1) === 34) { val += '"'; j = q + 2; continue }
        j = q + 1
        break
      }
      // anything between the closing quote and the separator is kept (lenient)
      let k = j
      while (k < n && text.charCodeAt(k) !== 44 && text.charCodeAt(k) !== 10 && text.charCodeAt(k) !== 13) k++
      row.push(val + text.slice(j, k))
      i = k
    } else {
      let k = i
      while (k < n) {
        c = text.charCodeAt(k)
        if (c === 44 || c === 10 || c === 13) break
        k++
      }
      row.push(text.slice(i, k))
      i = k
    }
    if (i >= n) { endRow(); break }
    c = text.charCodeAt(i)
    if (c === 44) {
      i++
      if (i === n) { row.push(''); endRow(); break }
    } else {
      endRow()
      i += c === 13 && text.charCodeAt(i + 1) === 10 ? 2 : 1
    }
  }
  const [head = [], ...rows] = out
  return { columns: head.map(h => h.trim()), rows }
}

// numbers as RAVEN and numpy print them: 1, -2.5, .5, 1.000000e+00, 1E-5, Fortran 1.0D+00,
// inf / -inf / infinity, nan. Returns null for anything else (text, empty, hex, booleans).
const NUM = /^[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?$/
export function parseNumber(raw: string): number | null {
  const s = raw.trim()
  if (!s) return null
  if (NUM.test(s)) return Number(s.replace(/[dD]/, 'e'))
  const l = s.toLowerCase()
  if (l === 'nan' || l === '+nan' || l === '-nan') return NaN
  if (/^[+]?inf(inity)?$/.test(l)) return Infinity
  if (/^-inf(inity)?$/.test(l)) return -Infinity
  return null
}

// a column is numeric when it has at least one number and every non-empty cell is a number
export function typeColumns(t: CsvTable): Column[] {
  return t.columns.map((name, j) => {
    const values = new Float64Array(t.rows.length)
    let missing = 0
    let numbers = 0
    let text = false
    for (let i = 0; i < t.rows.length; i++) {
      const cell = t.rows[i][j] ?? ''
      if (!cell.trim()) { values[i] = NaN; missing++; continue }
      const v = parseNumber(cell)
      if (v === null) { text = true; values[i] = NaN; continue }
      values[i] = v
      if (Number.isNaN(v)) missing++
      else numbers++
    }
    const kind: ColumnKind = text ? 'text' : numbers ? 'numeric' : 'empty'
    return { name, kind, values: kind === 'numeric' ? values : new Float64Array(0), missing }
  })
}

// One table per file; the chart gets one shared, ascending x array (rows of every file merged,
// duplicates kept) and one y array per (file, column), null where that row belongs to another
// file or the value is missing / not plottable on a log axis.
export interface PlotSource { label: string; columns: Column[] }
export interface AlignedSeries { label: string; file: string; column: string; values: (number | null)[] }
export interface Aligned { x: number[]; series: AlignedSeries[]; fileOf: number[]; rowOf: number[]; dropped: number }
export function alignSeries(sources: PlotSource[], xName: string, yNames: string[], opts: { logX?: boolean; logY?: boolean } = {}): Aligned {
  const pts: { x: number; f: number; r: number }[] = []
  let dropped = 0
  sources.forEach((s, f) => {
    const xc = s.columns.find(c => c.name === xName && c.kind === 'numeric')
    if (!xc) return
    for (let r = 0; r < xc.values.length; r++) {
      const x = xc.values[r]
      if (!Number.isFinite(x) || (opts.logX && x <= 0)) { dropped++; continue }
      pts.push({ x, f, r })
    }
  })
  pts.sort((a, b) => a.x - b.x || a.f - b.f || a.r - b.r)
  const multi = sources.length > 1
  const series: AlignedSeries[] = []
  sources.forEach((s, f) => {
    for (const y of yNames) {
      const yc = s.columns.find(c => c.name === y && c.kind === 'numeric')
      if (!yc) continue
      const values = pts.map(p => {
        if (p.f !== f) return null
        const v = yc.values[p.r]
        if (!Number.isFinite(v) || (opts.logY && v <= 0)) { dropped++; return null }
        return v
      })
      series.push({ label: multi ? `${s.label}: ${y}` : y, file: s.label, column: y, values })
    }
  })
  return { x: pts.map(p => p.x), series, fileOf: pts.map(p => p.f), rowOf: pts.map(p => p.r), dropped }
}

// what is on screen, as CSV: x and each shown y column; a file column when files are overlaid
export function alignedToCsv(a: Aligned, xName: string, sources: PlotSource[]): string {
  const multi = sources.length > 1
  const ys = [...new Set(a.series.map(s => s.column))]
  const head = [...(multi ? ['file'] : []), xName, ...ys]
  const lines = [head.map(quote).join(',')]
  const byKey = new Map(a.series.map(s => [`${s.file}\u0000${s.column}`, s]))
  for (let i = 0; i < a.x.length; i++) {
    const f = a.fileOf[i]
    const cells = ys.map(y => {
      const v = byKey.get(`${sources[f].label}\u0000${y}`)?.values[i]
      return v === null || v === undefined ? '' : String(v)
    })
    if (cells.every(c => c === '')) continue
    lines.push([...(multi ? [quote(sources[f].label)] : []), String(a.x[i]), ...cells].join(','))
  }
  return lines.join('\n') + '\n'
}

function quote(s: string) { return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s }

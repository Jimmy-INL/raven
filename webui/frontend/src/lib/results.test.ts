import { describe, expect, it } from 'vitest'
import { makeNode } from './deck'
import { deckWorkingDir, describeShown, filterRuns, joinPath, normalizePath, recall, remember, runParam, searchWithRun, useResults } from './results'

const memory = () => {
  const m = new Map<string, string>()
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => { m.set(k, v) }, m }
}

describe('paths', () => {
  it('normalizes and joins', () => {
    expect(normalizePath('/a/./b//c/../d')).toBe('/a/b/d')
    expect(joinPath('/runs/deck', '../out')).toBe('/runs/out')
    expect(joinPath('/runs/deck', '/abs/out')).toBe('/abs/out')
    expect(normalizePath('/..')).toBe('/')
  })
  it('finds the working directory a deck writes to', () => {
    const deck = makeNode('Simulation', {}, '', [makeNode('RunInfo', {}, '', [makeNode('WorkingDir', {}, ' results ')])])
    expect(deckWorkingDir(deck, '/x/deck')).toBe('/x/deck/results')
    expect(deckWorkingDir(makeNode('Simulation'), '/x/deck/')).toBe('/x/deck')
    expect(deckWorkingDir(deck, null)).toBeNull()
  })
})

describe('the ?run= link', () => {
  it('reads the folder', () => {
    expect(runParam('?run=%2Fa%2Fb&e2e')).toBe('/a/b')
    expect(runParam('?e2e')).toBeNull()
    expect(runParam('?run=')).toBeNull()
  })
  it('sets and removes run= and keeps the e2e flag', () => {
    expect(searchWithRun('?e2e', '/a b/c')).toBe('?e2e=&run=%2Fa+b%2Fc')
    expect(runParam(searchWithRun('?e2e', '/a b/c'))).toBe('/a b/c')
    expect(new URLSearchParams(searchWithRun('?e2e&run=%2Fold', '/new')).has('e2e')).toBe(true)
    expect(searchWithRun('?run=%2Fold&e2e=1', null)).toBe('?e2e=1')
    expect(searchWithRun('?run=%2Fold', null)).toBe('')
  })
})

describe('which run is shown', () => {
  const open = { deckName: 'deckA.xml', deckDir: '/w/a', workingDir: '/w/a/out' }
  it('says how the folder got there', () => {
    expect(describeShown({ folder: '/w/a/out', source: 'run', runName: 'deckA.xml' }, null, open).how).toBe('This Studio run (deckA.xml)')
    expect(describeShown({ folder: '/w/a/out', source: 'browse' }, null, open).how).toBe('Browsed folder')
    expect(describeShown({ folder: '/w/a/out', source: 'recent' }, null, open).how).toBe('A recent run')
  })
  it('flags results written by another deck', () => {
    const l = describeShown({ folder: '/w/b/out', source: 'recent' }, { deck: 'deckB.xml', deckDir: '/w/b', modified: 1 }, open)
    expect(l.writer).toBe('deckB.xml')
    expect(l.mismatch).toBe('Showing results of deckB.xml, not the open deck (deckA.xml).')
  })
  it('accepts the open deck as writer, by path or by name', () => {
    expect(describeShown({ folder: '/w/a/out', source: 'deck' }, { deck: 'deckA.xml', deckDir: '/w/a/', modified: 1 }, open).mismatch).toBeNull()
    expect(describeShown({ folder: '/s/1', source: 'run' }, { deck: 'deckA.xml', deckDir: null, modified: 1 }, open).mismatch).toBeNull()
    // same file name in another folder is another deck
    expect(describeShown({ folder: '/z/out', source: 'recent' }, { deck: 'deckA.xml', deckDir: '/z', modified: 1 }, open).mismatch).not.toBeNull()
  })
  it('without a known writer, compares with where the open deck writes', () => {
    expect(describeShown({ folder: '/elsewhere', source: 'browse' }, { deck: null, deckDir: null, modified: null }, open).mismatch).toMatch(/not the folder deckA.xml writes to/)
    expect(describeShown({ folder: '/w/a/out/', source: 'browse' }, null, open).mismatch).toBeNull()
    expect(describeShown({ folder: '/elsewhere', source: 'browse' }, null, { ...open, workingDir: null }).mismatch).toBeNull()
  })
})

describe('recent runs filter', () => {
  const runs = [{ name: 'mc', path: '/t/Samplers/mc', deck: 'test_mc.xml' }, { name: 'opt', path: '/t/Optimizers/ga', deck: 'ga.xml' }]
  it('matches every word against name, path and deck', () => {
    expect(filterRuns(runs, '')).toHaveLength(2)
    expect(filterRuns(runs, 'samplers')).toEqual([runs[0]])
    expect(filterRuns(runs, 'GA optim')).toEqual([runs[1]])
    expect(filterRuns(runs, 'mc ga')).toEqual([])
  })
})

describe('per-deck memory', () => {
  it('remembers the last folder per deck and drops the run id', () => {
    const kv = memory()
    remember('a.xml', { folder: '/a', source: 'run', runId: 'r1', runName: 'a.xml', finished: 5 }, kv)
    remember('b.xml', { folder: '/b', source: 'browse' }, kv)
    expect(recall('a.xml', kv)).toEqual({ folder: '/a', source: 'run', runId: null, runName: 'a.xml', finished: 5 })
    expect(recall('b.xml', kv)?.folder).toBe('/b')
    expect(recall('c.xml', kv)).toBeNull()
  })
  it('survives junk and a storage that throws', () => {
    const kv = memory()
    kv.m.set('studio.results.x.xml', '{not json')
    expect(recall('x.xml', kv)).toBeNull()
    kv.m.set('studio.results.x.xml', JSON.stringify({ folder: '/x', source: 'nonsense' }))
    expect(recall('x.xml', kv)).toBeNull()
    const broken = { getItem: () => { throw new Error('denied') }, setItem: () => { throw new Error('denied') } }
    expect(() => remember('x.xml', { folder: '/x', source: 'link' }, broken)).not.toThrow()
    expect(recall('x.xml', broken)).toBeNull()
  })
  it('the store keeps the iframe folder when the dashboard moved on by itself', () => {
    useResults.getState().open({ folder: '/one', source: 'recent' }, 'd.xml')
    expect(useResults.getState().frame).toBe('/one')
    useResults.getState().open({ folder: '/two', source: 'dashboard' }, 'd.xml', { keepFrame: true })
    expect(useResults.getState().shown?.folder).toBe('/two')
    expect(useResults.getState().frame).toBe('/one')
  })
})

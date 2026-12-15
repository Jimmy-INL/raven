import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { JSDOM } from 'jsdom'
import { parseXML } from './deck'
import { entitiesOf, refsOf } from './graph'
import { autoLayout, feedbackRefs, flowEdge, resolveOverlaps, NODE_W } from './layout'

globalThis.DOMParser = new JSDOM().window.DOMParser
const deckOf = (rel: string) => parseXML(readFileSync(new URL(`../../../../tests/framework/user_guide/${rel}`, import.meta.url), 'utf-8'))

describe('resolveOverlaps', () => {
  const size = { a: { w: 232, h: 200 }, b: { w: 232, h: 100 }, c: { w: 232, h: 100 } }
  it('pushes a node below the one it overlaps, by the real height', () => {
    const moved = resolveOverlaps({ a: { x: 0, y: 0 }, b: { x: 0, y: 120 } }, size)
    expect(moved.b.y).toBeGreaterThanOrEqual(200)
    expect(moved.a).toBeUndefined()
  })
  it('never moves a pinned (user-placed) node', () => {
    const moved = resolveOverlaps({ a: { x: 0, y: 0 }, b: { x: 0, y: 50 } }, size, new Set(['a', 'b']))
    expect(moved).toEqual({})
  })
  it('cascades: a pushed node pushes the next one', () => {
    const moved = resolveOverlaps({ a: { x: 0, y: 0 }, b: { x: 0, y: 150 }, c: { x: 0, y: 260 } }, size)
    expect(moved.c.y).toBeGreaterThanOrEqual(moved.b.y + 100)
  })
  it('leaves side-by-side columns alone', () => {
    expect(resolveOverlaps({ a: { x: 0, y: 0 }, b: { x: NODE_W + 120, y: 0 } }, size)).toEqual({})
  })
})

describe('feedback loops', () => {
  it('breaks the LimitSurfaceSearch loop at the data -> sampler wire, not sampler -> step', () => {
    const deck = deckOf('AdaptiveSamplingStrategies/adaptiveSamplingLSsearch.xml')
    const entities = entitiesOf(deck)
    const refs = refsOf(deck, entities)
    const fb = refsOf(deck, entities).filter(r => feedbackRefs(entities, refs).has(r.id))
    expect(fb.map(r => r.role)).toEqual(['TargetEvaluation'])
  })
  it('lays every non-feedback wire left to right', () => {
    for (const rel of ['AdaptiveSamplingStrategies/adaptiveSamplingLSsearch.xml', 'ForwardSamplingStrategies/forwardSamplingMontecarlo.xml']) {
      const deck = deckOf(rel)
      const entities = entitiesOf(deck)
      const refs = refsOf(deck, entities)
      const fb = feedbackRefs(entities, refs)
      const pos = autoLayout(entities, refs)
      for (const r of refs) {
        const e = flowEdge(r)
        if (!e || e[0] === e[1] || fb.has(r.id)) continue
        expect(pos[e[1]].x, `${rel}: ${r.role}`).toBeGreaterThan(pos[e[0]].x)
      }
    }
  })
  it('finds no loop in a plain forward-sampling deck', () => {
    const deck = deckOf('ForwardSamplingStrategies/forwardSamplingMontecarlo.xml')
    const entities = entitiesOf(deck)
    expect(feedbackRefs(entities, refsOf(deck, entities)).size).toBe(0)
  })
})

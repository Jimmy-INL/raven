import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { JSDOM } from 'jsdom'
import { parseXML } from './deck'
import { entitiesOf, refsOf } from './graph'
import { autoLayout, feedbackRefs, flowEdge, resolveOverlaps, revealViewport, NODE_W } from './layout'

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

describe('keeping new nodes in view', () => {
  const size = { width: 1000, height: 600 }
  const node = (x: number, y: number) => ({ x, y, w: 232, h: 110 })
  const vp = { x: 0, y: 0, zoom: 1 }

  it('does nothing when every new node is already on screen', () => {
    expect(revealViewport(vp, size, node(100, 100), [node(450, 100), node(450, 250)])).toBeNull()
    expect(revealViewport(vp, size, node(100, 100), [])).toBeNull()
  })

  it('pans left just enough when new nodes land past the right edge, keeping the zoom', () => {
    const next = revealViewport(vp, size, node(600, 100), [node(940, 100), node(940, 220)])!
    // right edge of the group (940 + 232) brought to width - margin (952)
    expect(next).toEqual({ x: 952 - 1172, y: 0, zoom: 1 })
  })

  it('pans on both axes when a new node is below and to the left, at the current zoom', () => {
    const next = revealViewport({ x: 0, y: 0, zoom: 0.8 }, size, node(200, 300), [node(-150, 640)])!
    expect(next.zoom).toBe(0.8)
    expect(next.x).toBeCloseTo(48 + 150 * 0.8)
    expect(next.y).toBeCloseTo(600 - 48 - (640 + 110) * 0.8)
    // the anchor is still on screen after the pan
    expect(200 * 0.8 + next.x).toBeGreaterThanOrEqual(0)
    expect(300 * 0.8 + next.y).toBeGreaterThanOrEqual(0)
  })

  it('zooms out, centered, only when the anchor and new nodes cannot fit at the current zoom', () => {
    const next = revealViewport(vp, size, node(0, 0), [node(1400, 0)])!
    expect(next.zoom).toBeCloseTo((1000 - 96) / 1632)
    expect(next.x + (1632 / 2) * next.zoom).toBeCloseTo(500)
    // never below the floor
    expect(revealViewport(vp, size, node(0, 0), [node(20000, 0)])!.zoom).toBe(0.3)
  })
})

// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'
import { discardableId, discardableIds, discardJustAdded } from './discard'
import { useDeck } from './store'
import { parseXML } from './deck'
import { entitiesOf } from './graph'

describe('taking back a block added by mistake', () => {
  it('is offered only until anything else changes', () => {
    expect(discardableId({ added: { id: 'n1', depth: 3 }, past: [1, 2, 3] })).toBe('n1')
    expect(discardableId({ added: { id: 'n1', depth: 3 }, past: [1, 2, 3, 4] })).toBeNull()
    expect(discardableId({ added: null, past: [] })).toBeNull()
    expect(discardableIds({ added: { id: 'n1', depth: 1, ids: ['n1', 'n2'] }, past: [1] })).toEqual(['n1', 'n2'])
    expect(discardableIds({ added: { id: 'n1', depth: 1, ids: ['n1', 'n2'] }, past: [1, 2] })).toEqual([])
  })
  it('removes the block in one undo step', () => {
    const s = useDeck.getState()
    s.setDeck(parseXML('<Simulation><Samplers/></Simulation>'))
    const withMc = parseXML('<Simulation><Samplers><MonteCarlo name="mc"/></Samplers></Simulation>')
    s.commit(withMc)
    const mc = entitiesOf(useDeck.getState().deck).find(e => e.name === 'mc')!
    s.setAdded(mc.id)
    expect(discardJustAdded()).toBe(true)
    expect(entitiesOf(useDeck.getState().deck).some(e => e.name === 'mc')).toBe(false)
    useDeck.getState().undo()
    expect(entitiesOf(useDeck.getState().deck).some(e => e.name === 'mc')).toBe(true)
    // after the take-back the offer is gone, so a second click does nothing
    expect(discardJustAdded()).toBe(false)
  })
})

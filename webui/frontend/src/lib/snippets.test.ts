// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'
import { insertSnippet, insertSnippetIntoDeck, snippetKey } from './snippets'
import { discardableId, discardableIds, discardJustAdded } from './discard'
import { useDeck } from './store'
import { parseXML, toXML } from './deck'
import { entitiesOf, refsOf, sequenceOf } from './graph'
import type { Snippet, SnippetBlock } from './api'

const MC = `<MonteCarlo name="mc">
  <samplerInit><limit>20</limit></samplerInit>
  <variable name="x"><distribution>sigma</distribution></variable>
</MonteCarlo>`
const STEP = `<MultiRun name="sample">
  <Input class="DataObjects" type="PointSet">placeholder</Input>
  <Model class="Models" type="ExternalModel">model</Model>
  <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
  <Output class="DataObjects" type="PointSet">samples</Output>
</MultiRun>`
const block = (b: string, type: string, name: string, xml: string): SnippetBlock => ({ block: b, type, subType: null, name, xml })
const snippet = (b: SnippetBlock, uses: SnippetBlock[] = []): Snippet => ({
  ...b, id: 1, deck: 'tests/framework/user_guide/x.xml', label: 'guide', description: 'x', refs: [], uses, size: 4, complete: 1, rare: 0,
})
const deckWith = (inner: string) => parseXML(`<Simulation><RunInfo><Sequence>sample</Sequence></RunInfo>${inner}</Simulation>`)

describe('inserting a real-deck snippet', () => {
  it('keys palette cards the way the backend does', () => {
    expect(snippetKey('Samplers', 'MonteCarlo')).toBe('Samplers|MonteCarlo|*')
    expect(snippetKey('Models', 'ROM', 'MSR')).toBe('Models|ROM|MSR')
  })

  it('keeps the name when free and its references as written', () => {
    const out = insertSnippet(deckWith(''), block('Samplers', 'MonteCarlo', 'mc', MC))
    const mc = entitiesOf(out.deck).find(e => e.type === 'MonteCarlo')!
    expect(mc.name).toBe('mc')
    expect(toXML(out.node)).toContain('<distribution>sigma</distribution>')
    // the distribution the deck lacks is a dangling reference ("Create it")
    const dangling = refsOf(out.deck).filter(r => !r.to)
    expect(dangling.map(r => r.targetName)).toEqual(['sigma'])
  })

  it('takes a free name when the deck has one already, and a Step joins the sequence', () => {
    const deck = deckWith('<Samplers><Grid name="mc"/></Samplers><Steps><MultiRun name="sample"/></Steps>')
    const out = insertSnippet(deck, block('Steps', 'MultiRun', 'sample', STEP))
    expect(out.node.attrs.name).toBe('sample2')
    expect(sequenceOf(out.deck)).toEqual(['sample', 'sample2'])
    // its Sampler reference still names mc: the user's own sampler of that name, typed MonteCarlo
    expect(toXML(out.node)).toContain('<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>')
    const again = insertSnippet(deck, block('Samplers', 'MonteCarlo', 'mc', MC))
    expect(again.node.attrs.name).toBe('mc2')
  })

  it('with what it uses: renames what is taken and points the references at the new names', () => {
    const deck = deckWith('<DataObjects><PointSet name="samples"/></DataObjects>')
    const uses = [
      block('DataObjects', 'PointSet', 'samples', '<PointSet name="samples"><Input>x</Input><Output>y</Output></PointSet>'),
      block('Samplers', 'MonteCarlo', 'mc', MC),
      block('Distributions', 'Uniform', 'sigma', '<Uniform name="sigma"><lowerBound>0</lowerBound><upperBound>1</upperBound></Uniform>'),
      block('OutStreams', 'Plot', 'plot', '<Plot name="plot" subType="GeneralPlot"><plotSettings><plot><x>samples|Input|x</x></plot></plotSettings></Plot>'),
    ]
    const out = insertSnippet(deck, block('Steps', 'MultiRun', 'sample', STEP), uses)
    expect(out.entities.map(e => e.name)).toEqual(['sample', 'samples2', 'mc', 'sigma', 'plot'])
    const step = toXML(out.node)
    expect(step).toContain('<Output class="DataObjects" type="PointSet">samples2</Output>')
    expect(step).toContain('placeholder')   // not in the source deck's uses: left as written
    const plot = entitiesOf(out.deck).find(e => e.name === 'plot')!
    expect(toXML(out.deck)).toContain('<x>samples2|Input|x</x>')
    expect(refsOf(out.deck).find(r => r.from === plot.id)?.to).toBe(out.entities[1].id)
    // the user's own PointSet is untouched
    expect(entitiesOf(out.deck).filter(e => e.name === 'samples')).toHaveLength(1)
  })

  it('is one undo step, selected, with the take-back x on it', () => {
    const s = useDeck.getState()
    const start = deckWith('')
    s.setDeck(start)
    const out = insertSnippetIntoDeck(snippet(block('Samplers', 'MonteCarlo', 'mc', MC), [
      block('Distributions', 'Uniform', 'sigma', '<Uniform name="sigma"/>')]), true)
    const now = useDeck.getState()
    expect(now.selected).toBe(out.node.id)
    expect(discardableId(now)).toBe(out.node.id)
    expect(entitiesOf(now.deck).map(e => e.name)).toEqual(['sigma', 'mc'])
    now.undo()
    expect(useDeck.getState().deck).toBe(start)
  })

  it('takes back everything an insert with what it uses added, in one undo step', () => {
    const s = useDeck.getState()
    const start = parseXML('<Simulation><RunInfo><Sequence>first</Sequence></RunInfo><Steps><IOStep name="first"/></Steps><DataObjects><PointSet name="mine"/></DataObjects></Simulation>')
    s.setDeck(start)
    const uses = [
      block('Samplers', 'MonteCarlo', 'mc', MC),
      block('Distributions', 'Uniform', 'sigma', '<Uniform name="sigma"/>'),
      block('DataObjects', 'PointSet', 'samples', '<PointSet name="samples"/>'),
    ]
    const out = insertSnippetIntoDeck(snippet(block('Steps', 'MultiRun', 'sample', STEP), uses), true)
    const added = useDeck.getState().added!
    expect(added.ids).toEqual(out.entities.map(e => e.id))
    expect(added.withUses).toBe(true)
    expect(discardableIds(useDeck.getState())).toHaveLength(4)
    const inserted = toXML(useDeck.getState().deck)
    const depth = useDeck.getState().past.length
    expect(discardJustAdded()).toBe(true)
    const after = useDeck.getState()
    expect(after.past.length).toBe(depth + 1)               // one step
    expect(entitiesOf(after.deck).map(e => e.name)).toEqual(['first', 'mine'])
    expect(toXML(after.deck)).toBe(toXML(start))            // the blocks the insert created go too
    after.undo()
    expect(toXML(useDeck.getState().deck)).toBe(inserted)   // Cmd Z brings all of them back
  })

  it('a plain Insert takes back only its block and gets the companion hint', () => {
    const s = useDeck.getState()
    s.setDeck(deckWith(''))
    insertSnippetIntoDeck(snippet(block('Samplers', 'MonteCarlo', 'mc', MC), [block('Distributions', 'Uniform', 'sigma', '<Uniform name="sigma"/>')]))
    const added = useDeck.getState().added!
    expect(added.withUses).toBe(false)
    expect(discardableIds(useDeck.getState())).toEqual([added.id])
  })
})

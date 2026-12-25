import { describe, expect, it } from 'vitest'
import { JSDOM } from 'jsdom'
import { makeNode, parseXML } from './deck'
import { entitiesOf, findById, refsOf } from './graph'
import { entityIssues, missingFields } from './issues'
import { createAllReferenced } from './create'
import type { NodeSpec } from './types'

globalThis.DOMParser = new JSDOM().window.DOMParser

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

describe('plain-name references that can only mean an entity', () => {
  const deckOf = (body: string) => parseXML(`<Simulation>${body}</Simulation>`)
  const issuesOf = (deck: ReturnType<typeof parseXML>) => {
    const ents = entitiesOf(deck)
    const refs = refsOf(deck, ents)
    return ents.flatMap(e => entityIssues(e, findById(deck, e.id)!, undefined, refs, ents))
  }
  const sampler = (dist: string, fn = '') => `<Samplers><MonteCarlo name="mc">
    <variable name="x"><distribution>${dist}</distribution></variable>${fn}</MonteCarlo></Samplers>`

  it('flags a Sampler variable whose distribution is not in the deck', () => {
    const issues = issuesOf(deckOf(sampler('dist1')))
    expect(issues.filter(i => i.kind === 'dangling')).toEqual([
      expect.objectContaining({ field: 'distribution', message: 'variable[x] / distribution points at "dist1", which is not in this deck' })])
  })

  it('flags a variable defined by a function that is not in the deck, also in a nested sampler', () => {
    const deck = deckOf(`<Samplers><EnsembleForward name="ens"><MonteCarlo name="inner">
      <variable name="y"><function>yOfX</function></variable></MonteCarlo></EnsembleForward></Samplers>`)
    expect(issuesOf(deck).filter(i => i.kind === 'dangling').map(i => i.field)).toEqual(['function'])
  })

  it('does not flag it when the name resolves, and asks no type for a plain name', () => {
    const deck = deckOf(`<Distributions><Uniform name="dist1"/></Distributions>${sampler('dist1')}`)
    const issues = issuesOf(deck)
    expect(issues.filter(i => i.kind === 'dangling' || i.kind === 'untyped')).toEqual([])
    expect(refsOf(deck).filter(r => r.role === 'distribution').map(r => [r.plain, !!r.to])).toEqual([[true, true]])
  })

  it('does not flag a name an ExternalXML may supply (the Studio opens decks unexpanded)', () => {
    const top = deckOf(`<ExternalXML node="Distributions" xmlToLoad="dists.xml"/>${sampler('dist1')}`)
    const inside = deckOf(`<Distributions><ExternalXML node="Normal" xmlToLoad="n.xml"/></Distributions>${sampler('dist1')}`)
    for (const deck of [top, inside]) expect(issuesOf(deck).filter(i => i.kind === 'dangling')).toEqual([])
    // other blocks loaded from a file do not hide it
    const other = deckOf(`<ExternalXML node="Models" xmlToLoad="m.xml"/>${sampler('dist1')}`)
    expect(issuesOf(other).filter(i => i.kind === 'dangling')).toHaveLength(1)
  })

  it('does not flag a typed reference into a block an ExternalXML loads, and says where it comes from', () => {
    const step = `<Steps><MultiRun name="run"><Input class="DataObjects" type="PointSet">in</Input>
      <Sampler class="Samplers" type="Grid">grid</Sampler><Output class="DataObjects" type="PointSet">out</Output></MultiRun></Steps>
      <DataObjects><PointSet name="in"/><PointSet name="out"/></DataObjects>`
    const top = deckOf(`<ExternalXML node="Samplers" xmlToLoad="shared/sharedSamplers.xml"/>${step}`)
    const inside = deckOf(`<Samplers><ExternalXML node="Grid" xmlToLoad="sharedSamplers.xml"/></Samplers>${step}`)
    for (const deck of [top, inside]) {
      expect(issuesOf(deck).filter(i => i.kind === 'dangling')).toEqual([])
      const ref = refsOf(deck).find(r => r.role === 'Sampler')!
      expect([ref.to, ref.external]).toEqual([null, 'sharedSamplers.xml'])
    }
    // other blocks loaded from a file do not hide it
    const other = deckOf(`<ExternalXML node="Models" xmlToLoad="m.xml"/>${step}`)
    expect(issuesOf(other).filter(i => i.kind === 'dangling').map(i => i.field)).toEqual(['Sampler'])
    expect(refsOf(other).find(r => r.role === 'Sampler')!.external).toBeUndefined()
  })

  it('a plot whose data object an ExternalXML loads has its source', () => {
    const plot = `<OutStreams><Plot name="p" subType="GeneralPlot"><plotSettings><plot><type>scatter</type>
      <x>PointSet|Input|X</x><y>PointSet|Output|Z</y></plot></plotSettings></Plot></OutStreams>`
    const loaded = deckOf(`${plot}<ExternalXML node="DataObjects" xmlToLoad="sharedDataObjects.xml"/>`)
    expect(issuesOf(loaded)).toEqual([])
    expect(refsOf(loaded).map(r => [r.role, r.targetName, r.external])).toEqual([['source', 'PointSet', 'sharedDataObjects.xml']])
    // without the file, the plot still needs a source
    expect(issuesOf(deckOf(plot)).map(i => i.field)).toEqual(['source'])
  })

  it('reads what RAVEN decks print and plot without a data object source', () => {
    // a Print of a ROM (Samplers/Restart/test_restart_sobol.xml)
    const rom = deckOf(`<Models><ROM name="romFine" subType="HDMRRom"/></Models>
      <OutStreams><Print name="romFine"><type>xml</type><source>romFine</source></Print></OutStreams>`)
    expect(issuesOf(rom)).toEqual([])
    expect(refsOf(rom).map(r => r.targetBlock)).toEqual(['Models'])
    // a SyntheticCloud plot names its data in <training> and <samples> (ROM/TimeSeries/ARMA/cloud_plot.xml)
    const cloud = deckOf(`<OutStreams><Plot name="cloud" subType="SyntheticCloud"><training>input</training><samples>synthetic</samples></Plot></OutStreams>`)
    expect(issuesOf(cloud).filter(i => i.kind === 'port')).toEqual([])
    // an <ExternalXML> inside a block is not an entity (test_External_XML.xml)
    const inner = deckOf(`<OutStreams><ExternalXML node="Print" xmlToLoad="p.xml"/></OutStreams>`)
    expect(entitiesOf(inner)).toEqual([])
  })

  it('never offers Create it for a reference an ExternalXML may supply', async () => {
    const deck = deckOf(`<ExternalXML node="Distributions" xmlToLoad="dists.xml"/>${sampler('dist1')}
      <Steps><MultiRun name="run"><Sampler class="Samplers" type="Grid">grid</Sampler></MultiRun></Steps>
      <ExternalXML node="Samplers" xmlToLoad="s.xml"/>`)
    const out = await createAllReferenced(deck)
    expect(out.created).toEqual([])
    expect(out.skipped).toEqual([])
    expect(out.deck).toBe(deck)
    expect(refsOf(deck).filter(r => r.external).map(r => [r.targetName, r.external])).toEqual([['dist1', 'dists.xml'], ['grid', 's.xml']])
  })

  it('asks no type for names read from plot settings', () => {
    const deck = deckOf(`<DataObjects><PointSet name="samples"><Input>x</Input><Output>y</Output></PointSet></DataObjects>
      <OutStreams><Plot name="p"><plotSettings><plot><type>scatter</type><x>samples|Input|x</x></plot></plotSettings></Plot></OutStreams>`)
    expect(issuesOf(deck).filter(i => i.kind === 'untyped')).toEqual([])
  })

  it('ignores names that may be a file or a variable: <source>, a ROM <Target>, a distribution outside a variable', () => {
    const deck = deckOf(`<Models><ROM name="rom" subType="MSR"><Target>y</Target></ROM>
      <PostProcessor name="pp" subType="LimitSurface"><distribution>notHere</distribution></PostProcessor></Models>
      <OutStreams><Print name="p"><type>csv</type><source>samples.csv</source></Print></OutStreams>`)
    expect(issuesOf(deck).filter(i => i.kind === 'dangling')).toEqual([])
    expect(refsOf(deck)).toEqual([])
  })
})

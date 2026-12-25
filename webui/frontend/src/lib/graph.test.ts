import { describe, expect, it } from 'vitest'
import { readFileSync } from 'node:fs'
import { JSDOM } from 'jsdom'
import { parseXML, toXML } from './deck'
import { addRef, entitiesOf, portsFor, refsOf, removeEntity, removeRef, renameEntity, renamePipeRefs, sequenceOf } from './graph'
import { entityIssues } from './issues'

// parseXML uses the browser DOMParser; give the test one
globalThis.DOMParser = new JSDOM().window.DOMParser

const deckText = readFileSync(new URL('../../../../tests/framework/user_guide/ForwardSamplingStrategies/forwardSamplingMontecarlo.xml', import.meta.url), 'utf-8')

describe('deck graph', () => {
  const deck = parseXML(deckText)
  const entities = entitiesOf(deck)
  const byName = (n: string, block?: string) => entities.find(e => e.name === n && (!block || e.block === block))!

  it('finds every named entity in entity blocks', () => {
    expect(entities.map(e => `${e.block}.${e.name}`)).toContain('Samplers.monteCarlo')
    expect(entities.filter(e => e.block === 'OutStreams')).toHaveLength(4)
  })

  it('resolves typed and plain-name references', () => {
    const refs = refsOf(deck)
    const sample = byName('sample')
    const sampleRefs = refs.filter(r => r.from === sample.id).map(r => `${r.role}->${r.targetName}`)
    expect(sampleRefs).toEqual(['Input->dummyIN', 'Model->projectile', 'Sampler->monteCarlo', 'Output->samples', 'Output->histories'])
    // same name in two blocks: the Print "samples" is resolved by class, the PointSet by <source>
    const print = byName('samples', 'OutStreams')
    const src = refs.find(r => r.from === print.id)!
    expect(src.to).toBe(byName('samples', 'DataObjects').id)
    const dist = refs.filter(r => r.from === byName('monteCarlo').id)
    expect(dist.map(r => r.path)).toEqual(['variable[v0] / distribution', 'variable[angle] / distribution'])
  })

  it('wires a step port into the deck in RAVEN order', () => {
    const step = byName('writeHistories')
    const port = portsFor('Steps', 'IOStep').find(p => p.role === 'Model')!
    const next = addRef(deck, step, port, byName('projectile'))
    const tags = entitiesOf(next).find(e => e.id === step.id)!
    const node = next.children.find(c => c.tag === 'Steps')!.children.find(c => c.id === tags.id)!
    expect(node.children.map(c => c.tag)).toEqual(['Input', 'Input', 'Model', 'Output', 'Output', 'Output', 'Output'])
    expect(toXML(node)).toContain('<Model class="Models" type="ExternalModel">projectile</Model>')
  })

  it('wires a distribution into a new sampler variable, and unwiring removes it', () => {
    const mc = byName('monteCarlo')
    const port = portsFor('Samplers', 'MonteCarlo').find(p => p.role === 'distribution')!
    const next = addRef(deck, mc, port, byName('vel_dist'), 'x0dist')
    const ref = refsOf(next).find(r => r.from === mc.id && r.path.startsWith('variable[x0dist]'))!
    expect(ref.to).toBe(byName('vel_dist').id)
    const back = removeRef(next, ref.id)
    expect(toXML(back)).toBe(toXML(deck))
  })

  it('renames an entity and every reference to it, including the Sequence', () => {
    const step = byName('sample')
    const next = renameEntity(deck, step, 'draw')
    expect(sequenceOf(next)).toEqual(['draw', 'writeHistories'])
    const mc = byName('monteCarlo')
    const renamed = renameEntity(deck, mc, 'mc')
    expect(toXML(renamed)).toContain('type="MonteCarlo">mc</Sampler>')
  })

  it('renaming a data object keeps the rest of every plot setting that names it', () => {
    const plots = parseXML(`<Simulation><Steps><MultiRun name="run"><Output class="DataObjects" type="PointSet">samples</Output></MultiRun></Steps>
      <DataObjects><PointSet name="samples"><Input>x</Input><Output>y</Output></PointSet><PointSet name="samplesB"/></DataObjects>
      <OutStreams><Plot name="p" subType="GeneralPlot"><plotSettings><plot><type>scatter</type>
        <x>samples|Input|x</x><y>samples|Output|y</y><z>samplesB|Output|y</z></plot></plotSettings></Plot>
      <Print name="dump"><type>csv</type><source>samples</source></Print></OutStreams></Simulation>`)
    const samples = entitiesOf(plots).find(e => e.name === 'samples')!
    const xml = toXML(renameEntity(plots, samples, 'samples2'))
    expect(xml).toContain('<x>samples2|Input|x</x>')
    expect(xml).toContain('<y>samples2|Output|y</y>')
    expect(xml).toContain('<z>samplesB|Output|y</z>')     // another data object whose name starts the same
    expect(xml).toContain('<source>samples2</source>')
    expect(xml).toContain('type="PointSet">samples2</Output>')
  })

  it('rewrites only the data names in plot-settings text', () => {
    const to = (n: string) => (n === 'out' ? 'out2' : undefined)
    expect(renamePipeRefs('out|Output|y', to)).toBe('out2|Output|y')
    expect(renamePipeRefs('  out|input|x ', to)).toBe('  out2|input|x ')
    expect(renamePipeRefs('ans2, dist2, out|Output|ans2', to)).toBe('ans2, dist2, out2|Output|ans2')
    expect(renamePipeRefs('outer|Output|y', to)).toBe('outer|Output|y')
    expect(renamePipeRefs('out', to)).toBe('out')
  })

  it('wiring the same reference twice is a no-op', () => {
    const step = byName('sample')
    const port = portsFor('Steps', 'MultiRun').find(p => p.role === 'Output')!
    expect(addRef(deck, step, port, byName('samples', 'DataObjects'))).toBe(deck)
  })

  it('a schema port and a default port with one role collapse to one', () => {
    const spec = { children: [{ name: 'source', attributes: [{ name: 'class' }, { name: 'type' }] }] }
    expect(portsFor('OutStreams', 'Plot', spec).filter(p => p.role === 'source')).toHaveLength(1)
  })

  it('flags a MultiRun that reads and writes the same data object (RAVEN refuses it)', () => {
    const step = byName('sample')
    const input = portsFor('Steps', 'MultiRun').find(p => p.role === 'Input')!
    const bad = addRef(deck, step, input, byName('samples', 'DataObjects'))
    const node = bad.children.find(c => c.tag === 'Steps')!.children.find(c => c.id === step.id)!
    const issues = entityIssues(step, node, undefined, refsOf(bad))
    expect(issues.some(i => i.kind === 'error' && i.message.includes('"samples" is both an Input and an Output'))).toBe(true)
    const okNode = deck.children.find(c => c.tag === 'Steps')!.children.find(c => c.id === step.id)!
    expect(entityIssues(step, okNode, undefined, refsOf(deck)).some(i => i.kind === 'error')).toBe(false)
  })

  it('a reference that finds its entity but names no type offers that entity\'s type', () => {
    const d = parseXML('<Simulation><Samplers><MonteCarlo name="mc"/></Samplers><Steps><MultiRun name="s">' +
      '<Sampler class="Samplers">mc</Sampler><Input class="Files" type="">in.txt</Input></MultiRun></Steps></Simulation>')
    const ents = entitiesOf(d)
    const step = ents.find(e => e.name === 's')!
    const node = d.children.find(c => c.tag === 'Steps')!.children[0]
    const spec = { name: 'MultiRun', description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
      attributes: [], children: [{ name: 'Sampler', description: '', contentType: { type: 'string', xmlType: 'xsd:string', enum: null }, strict: true, ordered: false,
        attributes: [{ name: 'class', required: true, default: null, description: '', type: 'string', xmlType: 'xsd:string', enum: null },
          { name: 'type', required: true, default: null, description: '', type: 'string', xmlType: 'xsd:string', enum: null }], children: [], minOccurs: 0, maxOccurs: 1 }] }
    const issues = entityIssues(step, node, spec, refsOf(d, ents), ents)
    expect(issues.filter(i => i.kind === 'untyped')).toEqual([expect.objectContaining({ fixType: 'MonteCarlo', field: 'Sampler / type' })])
    // the bare "type is required" for that reference is replaced, not shown twice
    expect(issues.some(i => i.kind === 'missing' && i.field === 'Sampler / type')).toBe(false)
  })

  it('removing a step drops it from the Sequence', () => {
    expect(sequenceOf(removeEntity(deck, byName('sample')))).toEqual(['writeHistories'])
  })
})

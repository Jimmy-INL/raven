import { beforeEach, describe, expect, it, vi } from 'vitest'
import { JSDOM } from 'jsdom'
import type { BlockSummary, NodeSpec } from './types'

// the schema service, stubbed: a spec with a required name and one required child, and a small catalog
const leaf = (name: string, minOccurs = 0): NodeSpec => ({
  name, description: '', contentType: { type: 'StringType', xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [], children: [], minOccurs, maxOccurs: 1,
})
const specOf = (type: string): NodeSpec => ({
  name: type, description: '', contentType: { type: null, xmlType: null, enum: null }, strict: true, ordered: false,
  attributes: [{ name: 'name', required: true, default: null, description: '', type: 'string', xmlType: 'xsd:string', enum: null }],
  children: type === 'MonteCarlo' ? [{ ...leaf('samplerInit', 1), contentType: { type: null, xmlType: null, enum: null }, children: [leaf('limit', 1)] }] : [],
})
const summary = (entities: string[]): BlockSummary => ({ description: '', entities, subTyped: {}, summaries: {}, subSummaries: {} })
const blocks: Record<string, BlockSummary> = {
  Samplers: summary(['Grid', 'MonteCarlo']),
  Models: summary(['Dummy', 'ExternalModel', 'ROM']),
  DataObjects: summary(['DataSet', 'HistorySet', 'PointSet']),
  Functions: summary(['External']),
  Distributions: summary(['Beta', 'Normal', 'Uniform']),
  Files: summary(['CSV', 'Input', 'RAVEN']),
}
vi.mock('./api', () => ({
  api: {
    entity: vi.fn(async (_block: string, type: string) => specOf(type)),
    blocks: vi.fn(async () => blocks),
  },
}))

import { findNode, parseXML } from './deck'
import { createAllReferenced, createAndWire, createReferenced, spotBeside, targetOf } from './create'
import { entitiesOf, portsFor, refsOf, sequenceOf } from './graph'
import { useDeck } from './store'

globalThis.DOMParser = new JSDOM().window.DOMParser

const deckXML = (steps: string, extra = '') => `<Simulation>
  <RunInfo><WorkingDir>work</WorkingDir><Sequence>run</Sequence></RunInfo>
  ${extra}
  <Steps>${steps}</Steps>
</Simulation>`
const multiRun = (inner: string) => `<MultiRun name="run">${inner}</MultiRun>`
const refTo = (deck: ReturnType<typeof parseXML>, name: string) => refsOf(deck).find(r => r.targetName === name)!

describe('create what a reference names', () => {
  beforeEach(() => vi.clearAllMocks())

  it('creates a missing Sampler in a new Samplers block, with the referenced name and type', async () => {
    const deck = parseXML(deckXML(multiRun('<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>')))
    expect(deck.children.some(c => c.tag === 'Samplers')).toBe(false)
    const out = await createReferenced(deck, refTo(deck, 'mc'))
    if ('choices' in out) throw new Error('expected a created entity')
    const samplers = out.deck.children.find(c => c.tag === 'Samplers')!
    expect(samplers.children).toHaveLength(1)
    expect(samplers.children[0].tag).toBe('MonteCarlo')
    expect(samplers.children[0].attrs.name).toBe('mc')
    // the schema scaffold came with it
    expect(samplers.children[0].children.map(c => c.tag)).toEqual(['samplerInit'])
    expect(out.entity).toMatchObject({ block: 'Samplers', type: 'MonteCarlo', name: 'mc' })
    // the reference now resolves; the block sits before Steps; nothing else changed
    expect(refTo(out.deck, 'mc').to).toBe(out.node.id)
    expect(out.deck.children.map(c => c.tag)).toEqual(['RunInfo', 'Samplers', 'Steps'])
    expect(sequenceOf(out.deck)).toEqual(['run'])
  })

  it('reuses an existing block and keeps the exact name even when it would not be unique-looking', async () => {
    const deck = parseXML(deckXML(multiRun('<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>'),
      '<Samplers><Grid name="grid"/></Samplers>'))
    const out = await createReferenced(deck, refTo(deck, 'mc'))
    if ('choices' in out) throw new Error('expected a created entity')
    expect(out.deck.children.filter(c => c.tag === 'Samplers')).toHaveLength(1)
    const names = out.deck.children.find(c => c.tag === 'Samplers')!.children.map(c => c.attrs.name)
    expect(names).toEqual(['grid', 'mc'])
  })

  it('returns the choices when the type is not given, and creates the one picked', async () => {
    const deck = parseXML(deckXML(multiRun('<Model class="Models" type="">model</Model>')))
    const ref = refTo(deck, 'model')
    const out = await createReferenced(deck, ref)
    expect(out).toEqual({ choices: [
      { block: 'Models', type: 'Dummy' }, { block: 'Models', type: 'ExternalModel' }, { block: 'Models', type: 'ROM' },
    ] })
    const picked = await createReferenced(deck, ref, { block: 'Models', type: 'ExternalModel' })
    if ('choices' in picked) throw new Error('expected a created entity')
    expect(picked.entity).toMatchObject({ block: 'Models', type: 'ExternalModel', name: 'model' })
    // the reference now names the type it points at
    const refNode = picked.deck.children.find(c => c.tag === 'Steps')!.children[0].children[0]
    expect(refNode.attrs).toEqual({ class: 'Models', type: 'ExternalModel' })
    expect(refTo(picked.deck, 'model').to).toBe(picked.node.id)
  })

  it('still offers to create when the type attribute was deleted, and writes the picked type back', async () => {
    const deck = parseXML(deckXML(multiRun('<Sampler class="Samplers">mc</Sampler>')))
    const ref = refTo(deck, 'mc')
    expect(ref.to).toBeNull()
    const out = await createReferenced(deck, ref)
    expect('choices' in out).toBe(true)
    const picked = await createReferenced(deck, ref, { block: 'Samplers', type: 'MonteCarlo' })
    if ('choices' in picked) throw new Error('expected a created entity')
    const refNode = picked.deck.children.find(c => c.tag === 'Steps')!.children[0].children[0]
    expect(refNode.attrs).toEqual({ class: 'Samplers', type: 'MonteCarlo' })
    expect(refTo(picked.deck, 'mc').to).toBe(picked.node.id)
  })

  it('treats an unknown type as undetermined, and needs no choice for a one-type block or a file', () => {
    const at = (xml: string) => parseXML(xml)
    expect(targetOf(at('<Sampler class="Samplers" type="MonteCrlo">mc</Sampler>'), undefined, blocks))
      .toEqual({ choices: [{ block: 'Samplers', type: 'Grid' }, { block: 'Samplers', type: 'MonteCarlo' }] })
    expect(targetOf(at('<Function class="Functions" type="">f</Function>'), undefined, blocks))
      .toEqual({ target: { block: 'Functions', type: 'External' } })
    expect(targetOf(at('<Input class="Files" type="">in.txt</Input>'), undefined, blocks))
      .toEqual({ target: { block: 'Files', type: 'Input' } })
    // a class that is not a block: the referencing port says which blocks fit
    const step = { id: 's', block: 'Steps', type: 'MultiRun', name: 'run' }
    expect(targetOf(at('<Output class="" type="PointSet">out</Output>'), step, blocks))
      .toEqual({ target: { block: 'DataObjects', type: 'PointSet' } })
  })

  it('creates the distribution a Sampler variable names, asking its type, and keeps the plain name', async () => {
    const deck = parseXML(`<Simulation><Samplers><MonteCarlo name="mc">
      <variable name="x"><distribution>dist1</distribution></variable></MonteCarlo></Samplers></Simulation>`)
    const ref = refTo(deck, 'dist1')
    expect(ref).toMatchObject({ to: null, plain: true, targetBlock: 'Distributions' })
    expect(await createReferenced(deck, ref)).toEqual({ choices: [
      { block: 'Distributions', type: 'Beta' }, { block: 'Distributions', type: 'Normal' }, { block: 'Distributions', type: 'Uniform' },
    ] })
    const picked = await createReferenced(deck, ref, { block: 'Distributions', type: 'Uniform' })
    if ('choices' in picked) throw new Error('expected a created entity')
    expect(picked.entity).toMatchObject({ block: 'Distributions', type: 'Uniform', name: 'dist1' })
    // RAVEN reads <distribution> as a plain name: no class or type written onto it
    expect(findNode(picked.deck, ref.id)!.attrs).toEqual({})
    expect(refTo(picked.deck, 'dist1').to).toBe(picked.node.id)
  })

  it('creates the function a variable names without a choice (one Functions type)', async () => {
    const deck = parseXML(`<Simulation><Samplers><Grid name="g">
      <variable name="y"><function>yOfX</function></variable></Grid></Samplers></Simulation>`)
    const out = await createAllReferenced(deck)
    expect(out.skipped).toEqual([])
    expect(out.created.map(c => `${c.entity.block}/${c.entity.type}/${c.entity.name}`)).toEqual(['Functions/External/yOfX'])
  })

  it('a file reference keeps its empty type', async () => {
    const deck = parseXML(deckXML(multiRun('<Input class="Files" type="">in.txt</Input>')))
    const out = await createReferenced(deck, refTo(deck, 'in.txt'))
    if ('choices' in out) throw new Error('expected a created entity')
    const refNode = out.deck.children.find(c => c.tag === 'Steps')!.children[0].children[0]
    expect(refNode.attrs).toEqual({ class: 'Files', type: '' })
    expect(out.deck.children.find(c => c.tag === 'Files')!.children[0]).toMatchObject({ tag: 'Input', attrs: { name: 'in.txt' } })
  })

  it('creates all that it can, once per name, and returns the ones that need a pick', async () => {
    const deck = parseXML(deckXML(multiRun(`
      <Input class="DataObjects" type="PointSet">placeholder</Input>
      <Model class="Models" type="">model</Model>
      <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
      <Output class="DataObjects" type="PointSet">samples</Output>`)
      + '<IOStep name="dump"><Input class="DataObjects" type="PointSet">samples</Input><Output class="Files" type="">out.csv</Output></IOStep>'))
    const out = await createAllReferenced(deck)
    expect(out.created.map(c => `${c.entity.block}.${c.entity.name}`)).toEqual(['DataObjects.placeholder', 'Samplers.mc', 'DataObjects.samples', 'Files.out.csv'])
    expect(out.skipped.map(s => s.ref.targetName)).toEqual(['model'])
    const dangling = refsOf(out.deck).filter(r => !r.to).map(r => r.targetName)
    expect(dangling).toEqual(['model'])
    expect(entitiesOf(out.deck).filter(e => e.name === 'samples')).toHaveLength(1)
  })

  it('undo restores the deck as it was before a create', async () => {
    const deck = parseXML(deckXML(multiRun('<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>')))
    useDeck.getState().setDeck(deck)
    const out = await createAllReferenced(useDeck.getState().deck)
    useDeck.getState().commit(out.deck)
    expect(useDeck.getState().deck.children.some(c => c.tag === 'Samplers')).toBe(true)
    useDeck.getState().undo()
    expect(useDeck.getState().deck).toBe(deck)
    expect(refTo(useDeck.getState().deck, 'mc').to).toBeNull()
  })

  it('createAndWire makes an entity and the reference to it', async () => {
    const deck = parseXML(deckXML(multiRun('')))
    const step = entitiesOf(deck).find(e => e.name === 'run')!
    const port = portsFor('Steps', 'MultiRun').find(p => p.role === 'Sampler')!
    const out = await createAndWire(deck, step, port, 'Samplers', 'MonteCarlo')
    const ref = refsOf(out.deck).find(r => r.from === step.id)!
    expect(ref).toMatchObject({ role: 'Sampler', to: out.node.id, targetName: out.entity.name, targetBlock: 'Samplers' })
  })

  it('places a created entity beside the one that references it, on the side the data flows', () => {
    const base = { id: 'r', from: 'step', to: null, targetName: 'x', path: '' }
    const layout = { step: { x: 500, y: 200 } }
    expect(spotBeside(layout, { ...base, role: 'Sampler' })!.x).toBeLessThan(500)
    expect(spotBeside(layout, { ...base, role: 'Output' })!.x).toBeGreaterThan(500)
    // a slot already taken pushes the next one down or up
    const first = spotBeside(layout, { ...base, role: 'Output' })!
    const second = spotBeside({ ...layout, a: first }, { ...base, role: 'Output' })!
    expect(second.x).toBe(first.x)
    expect(second.y).not.toBe(first.y)
    expect(spotBeside({}, { ...base, role: 'Output' })).toBeNull()
  })
})

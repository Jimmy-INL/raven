import { describe, expect, it } from 'vitest'
import { applyData, applyModel, defaultAnswers, newVariable } from './Workflows'
import type { WorkflowInfo } from '../lib/api'

const distributions = {
  Uniform: [{ name: 'lowerBound', label: 'Lower bound', default: 0 }, { name: 'upperBound', label: 'Upper bound', default: 1 }],
  Normal: [{ name: 'mean', label: 'Mean', default: 0 }, { name: 'sigma', label: 'Standard deviation', default: 1 }],
}
const uq: WorkflowInfo = {
  id: 'uncertaintyPropagation', title: 'UQ', category: 'UQ', summary: '', description: '', steps: ['sample'], distributions,
  fields: [
    { name: 'model', label: 'Model', kind: 'model', default: null, help: '', required: true },
    { name: 'variables', label: 'Inputs', kind: 'variables', default: null, help: '', required: true },
    { name: 'outputs', label: 'Outputs', kind: 'names', default: null, help: '', required: true },
    { name: 'samples', label: 'Samples', kind: 'int', default: 100, help: '', required: true },
  ],
}
const opt: WorkflowInfo = {
  ...uq, id: 'optimization',
  fields: [
    { name: 'model', label: 'Model', kind: 'model', default: null, help: '', required: true },
    { name: 'variables', label: 'Design variables', kind: 'bounds', default: null, help: '', required: true },
    { name: 'outputs', label: 'Outputs', kind: 'names', default: null, help: '', required: true },
    { name: 'objective', label: 'Objective', kind: 'text', default: null, help: '', required: true, source: 'outputs' },
  ],
}
const design: WorkflowInfo = { ...uq, id: 'designOfExperiments', fields: [uq.fields[1], uq.fields[3]] }
const model = { file: 'model.py', inputs: ['a', 'b'], outputs: ['y', 'z'] }

describe('workflow form', () => {
  it('starts from the template defaults', () => {
    expect(defaultAnswers(uq)).toEqual({ model: '', variables: [], outputs: '', samples: 100 })
    // without a model to scan, a variables field starts with one input to edit
    expect(defaultAnswers(design).variables).toEqual([{ name: 'x1', distribution: 'Uniform', params: { lowerBound: 0, upperBound: 1 } }])
  })

  it('takes inputs and outputs from the picked model', () => {
    const a = applyModel(uq, defaultAnswers(uq), model)
    expect(a.model).toBe('model.py')
    expect((a.variables as { name: string }[]).map(v => v.name)).toEqual(['a', 'b'])
    expect(a.outputs).toBe('y, z')
  })

  it('keeps what the user already typed', () => {
    const typed = { ...defaultAnswers(uq), outputs: 'q', variables: [newVariable(uq, uq.fields[1], 'k')] }
    const a = applyModel(uq, typed, model)
    expect(a.outputs).toBe('q')
    expect((a.variables as { name: string }[]).map(v => v.name)).toEqual(['k'])
  })

  it('fills optimization bounds and the objective from the model', () => {
    const a = applyModel(opt, defaultAnswers(opt), model)
    expect(a.variables).toEqual([{ name: 'a', lower: 0, upper: 1, initial: '' }, { name: 'b', lower: 0, upper: 1, initial: '' }])
    expect(a.objective).toBe('y')
  })

  it('splits a picked CSV into inputs and the last column as output, keeping typed fields', () => {
    const fromData: WorkflowInfo = {
      ...uq, id: 'surrogateFromData',
      fields: [
        { name: 'data', label: 'Data', kind: 'data', default: null, help: '', required: true },
        { name: 'inputs', label: 'Inputs', kind: 'names', default: null, help: '', required: true },
        { name: 'outputs', label: 'Outputs', kind: 'names', default: null, help: '', required: true },
      ],
    }
    const csv = { file: 'runs/data.csv', columns: ['x1', 'x2', 'y'] }
    expect(defaultAnswers(fromData).data).toBe('')
    expect(applyData(fromData, defaultAnswers(fromData), csv, 'data')).toEqual({ data: 'runs/data.csv', inputs: 'x1, x2', outputs: 'y' })
    expect(applyData(fromData, { ...defaultAnswers(fromData), outputs: 'x2, y' }, csv, 'data').outputs).toBe('x2, y')
  })

  it('restricts the distributions a field allows', () => {
    const field = { ...uq.fields[1], distributions: ['Normal'] }
    expect(newVariable(uq, field, 'x').distribution).toBe('Normal')
  })
})

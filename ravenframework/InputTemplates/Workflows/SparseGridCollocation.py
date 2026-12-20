# Copyright 2017 Battelle Energy Alliance, LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
  Workflow template: sparse-grid stochastic collocation. The model runs at the collocation points of a
  sparse grid, a polynomial chaos expansion (GaussPolynomialRom) is fitted, its statistics are written,
  and it is scored against the model at random points.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from .WorkflowTemplate import WorkflowTemplate, field
from .SurrogateTraining import scoreNames


class SparseGridCollocation(WorkflowTemplate):
  """ Sparse-grid stochastic collocation with a polynomial chaos surrogate. """
  wid = 'sparseGridCollocation'
  title = 'Stochastic collocation (sparse grid)'
  category = 'Surrogate models'
  summary = 'Polynomial chaos surrogate from a sparse grid: moments and a fast model in few runs.'
  description = ('Runs the model at the collocation points of a sparse grid chosen for the input '
                 'distributions, fits a polynomial chaos expansion (GaussPolynomialRom) of the chosen '
                 'order, and writes its statistics (mean, variance and Sobol sensitivity indices from the '
                 'expansion). Then scores the expansion against the model at random points. Suits smooth '
                 'models with a handful of inputs; the number of runs grows with the order and the number '
                 'of inputs. Writes collocation.csv, surrogate_statistics.csv, validation_model.csv, '
                 'validation_surrogate.csv and score.csv in the results folder.')
  steps = ('sample', 'train', 'surrogateStatistics', 'validateModel', 'validateSurrogate', 'score', 'writeData')
  skeleton = 'sparseGridCollocation.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Uncertain inputs', 'variables', distributions=['Uniform', 'Normal'],
                  help='Uniform inputs get Legendre polynomials, normal inputs Hermite polynomials.'),
            cls.outputsField(),
            cls.constantsField(),
            field('order', 'Polynomial order', 'int', default=2, min=1, max=8,
                  help='Highest total polynomial degree. Oscillating models need higher orders (the run count grows '
                       'fast); check the R2 in score.csv and raise the order if it is low.'),
            field('indexSet', 'Index set', 'choice', default='TotalDegree',
                  choices=[{'value': 'TotalDegree', 'label': 'Total degree'},
                           {'value': 'HyperbolicCross', 'label': 'Hyperbolic cross (fewer runs)'},
                           {'value': 'TensorProduct', 'label': 'Tensor product (most runs)'}],
                  help='Which polynomial combinations the expansion keeps.'),
            field('validationSamples', 'Validation runs', 'int', default=20, min=2,
                  help='Model runs at random points to score the expansion.'),
            cls.seedField(), cls.batchField(), cls.workingDirField('sparseGrid')]

  def createWorkflow(self, model=None, variables=None, outputs=None, constants=None, order=2,
                     indexSet='TotalDegree', validationSamples=20, seed=42, batchSize=1,
                     workingDir='sparseGrid', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, uncertain inputs (Uniform or Normal)
      @ In, outputs, list, output names
      @ In, constants, list, fixed inputs
      @ In, order, int, polynomial order
      @ In, indexSet, str, GaussPolynomialRom index set
      @ In, validationSamples, int, validation runs
      @ In, seed, int, random seed
      @ In, batchSize, int, parallel runs
      @ In, workingDir, str, results folder
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    deck = WorkflowTemplate.createWorkflow(self, **kwargs)
    names = [v['name'] for v in variables]
    self._setText(deck, 'RunInfo/WorkingDir', workingDir)
    self._setText(deck, 'RunInfo/batchSize', batchSize)
    self._setGroup(deck, 'inputVariables', names)
    self._setGroup(deck, 'outputVariables', outputs)
    self._setGroup(deck, 'scoreVariables', scoreNames(outputs))
    self._setModel(deck, model, names + [c['name'] for c in constants or []], outputs, workingDir)
    rom = deck.find('Models/ROM')
    self._setList(rom.find('Features'), names)
    self._setList(rom.find('Target'), outputs)
    self._setText(rom, 'IndexSet', indexSet)
    self._setText(rom, 'PolynomialOrder', order)
    score = deck.find("Models/PostProcessor[@name='scorePP']")
    self._setList(score.find('Features'), [f'validationModel|Output|{o}' for o in outputs])
    self._setList(score.find('Targets'), [f'validationSurrogate|Output|{o}' for o in outputs])
    self._addDistributions(deck, variables)
    grid = deck.find('Samplers/SparseGridCollocation')
    romRef = grid.find('ROM')
    grid.remove(romRef)
    self._addSamplerVariables(grid, variables)
    self._addConstants(grid, constants)
    grid.append(romRef)
    self._addSampler(deck, 'validationSampler', 'MonteCarlo', variables, constants, validationSamples, seed)
    # each output at the validation points, the model (dots) and the surrogate (red crosses) on the same axes
    # (RAVEN plots x and y from one data object, so the two cannot be plotted against each other)
    panels = []
    for k, o in enumerate(outputs[:9]):
      panels.append({'type': 'scatter', 'x': f'validationModel|Input|{names[0]}', 'y': f'validationModel|Output|{o}',
                     'xlabel': names[0], 'ylabel': o, 'at': k})
      panels.append({'type': 'scatter', 'x': f'validationSurrogate|Input|{names[0]}', 'y': f'validationSurrogate|Output|{o}',
                     'at': k, 'nodes': {'marker': 'x', 'kwargs': {'color': 'red'}}})
    self._addPlots(deck, [('validation', 'Model (dots) and surrogate (red crosses) at the validation points', panels)])
    return deck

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
  Workflow template: minimize or maximize one model output over bounded inputs with gradient descent
  (SPSA gradient estimates, so no derivatives are needed).

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from ...utils import xmlUtils
from .WorkflowTemplate import WorkflowTemplate, WorkflowInputError, field


class Optimization(WorkflowTemplate):
  """ Bounded single-objective optimization by gradient descent. """
  wid = 'optimization'
  title = 'Optimize a model output'
  category = 'Optimization'
  summary = 'Find the inputs, within bounds, that minimize or maximize one output.'
  description = ('Runs RAVEN\'s gradient descent optimizer from the initial point, estimating gradients '
                 'with SPSA (two model runs per step, no derivatives needed) and adapting the step size '
                 'from the gradient history, until the gradient is small or the run limit is reached. '
                 'Writes solution.csv (the path of the optimizer: one row per accepted iteration) and '
                 'evaluations.csv (every model run) in the results folder.')
  steps = ('optimize', 'writeSolution')
  skeleton = 'optimization.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Design variables', 'bounds',
                  help='Each input the optimizer may change, with its bounds and starting value.'),
            cls.outputsField(),
            field('objective', 'Objective', 'text', source='outputs',
                  help='The output to optimize (one of the model outputs).'),
            field('goal', 'Goal', 'choice', default='min',
                  choices=[{'value': 'min', 'label': 'Minimize'}, {'value': 'max', 'label': 'Maximize'}]),
            cls.constantsField(),
            field('limit', 'Run limit', 'int', default=500, min=2,
                  help='Largest number of model runs before the optimizer stops.'),
            field('tolerance', 'Gradient tolerance', 'float', default=1e-2, min=0.0,
                  help='The optimizer stops once the gradient magnitude falls below this.'),
            cls.seedField(), cls.batchField(), cls.workingDirField('optimization')]

  @classmethod
  def resolve(cls, values):
    """
      Also checks that the objective is one of the outputs.
      @ In, values, dict, answers
      @ Out, resolved, dict, checked answers
    """
    resolved = super().resolve(values)
    if resolved['objective'] not in resolved['outputs']:
      raise WorkflowInputError('objective', f'"{resolved["objective"]}" is not one of the model outputs '
                                            f'({", ".join(resolved["outputs"])}).')
    return resolved

  def createWorkflow(self, model=None, variables=None, outputs=None, objective=None, goal='min',
                     constants=None, limit=500, tolerance=1e-2, seed=42, batchSize=1,
                     workingDir='optimization', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, design variables {'name', 'lower', 'upper', 'initial'}
      @ In, outputs, list, output names
      @ In, objective, str, output to optimize
      @ In, goal, str, 'min' or 'max'
      @ In, constants, list, fixed inputs
      @ In, limit, int, run limit
      @ In, tolerance, float, gradient convergence tolerance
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
    self._setModel(deck, model, names + [c['name'] for c in constants or []], outputs, workingDir)
    self._setText(deck, "DataObjects/PointSet[@name='solutionData']/Output",
                  ', '.join(['iteration'] + names + outputs))
    dists = deck.find('Distributions')
    opt = deck.find('Optimizers/GradientDescent')
    self._setText(opt, 'objective', objective)
    self._setText(opt, 'samplerInit/limit', limit)
    self._setText(opt, 'samplerInit/initialSeed', seed)
    self._setText(opt, 'samplerInit/type', goal)
    self._setText(opt, 'convergence/gradient', tolerance)
    anchor = list(opt).index(opt.find('TargetEvaluation'))
    for k, var in enumerate(variables):
      dist = xmlUtils.newNode('Uniform', attrib={'name': f'{var["name"]}_dist'})
      dist.append(xmlUtils.newNode('lowerBound', text=self._num(var['lower'])))
      dist.append(xmlUtils.newNode('upperBound', text=self._num(var['upper'])))
      dists.append(dist)
      node = xmlUtils.newNode('variable', attrib={'name': var['name']})
      node.append(xmlUtils.newNode('distribution', text=f'{var["name"]}_dist'))
      node.append(xmlUtils.newNode('initial', text=self._num(var['initial'])))
      opt.insert(anchor + k, node)
    for k, const in enumerate(constants or []):
      opt.insert(anchor + len(variables) + k,
                 xmlUtils.newNode('constant', attrib={'name': const['name']}, text=self._num(const['value'])))
    panels = [{'type': 'line', 'x': 'solutionData|Output|iteration', 'y': f'solutionData|Output|{objective}',
               'xlabel': 'iteration', 'ylabel': objective}]
    if len(names) > 1:
      # the path of the optimizer through the first two design variables
      panels.append({'type': 'line', 'x': f'solutionData|Output|{names[0]}', 'y': f'solutionData|Output|{names[1]}',
                     'xlabel': names[0], 'ylabel': names[1]})
    self._addPlots(deck, [('convergence', 'Objective by iteration and the path in the design space', panels)])
    return deck

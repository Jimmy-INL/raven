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
  Workflow template: Bayesian optimization of an expensive model with a Gaussian-process surrogate.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from ...utils import xmlUtils
from .WorkflowTemplate import WorkflowTemplate, WorkflowInputError, field

ACQUISITIONS = [
  {'value': 'ExpectedImprovement', 'label': 'Expected improvement'},
  {'value': 'LowerConfidenceBound', 'label': 'Lower confidence bound'},
  {'value': 'ProbabilityOfImprovement', 'label': 'Probability of improvement'},
]


class BayesianOptimization(WorkflowTemplate):
  """ Bounded single-objective Bayesian optimization (Gaussian process + acquisition function). """
  wid = 'bayesianOptimization'
  title = 'Optimize an expensive model (Bayesian)'
  category = 'Optimization'
  summary = 'Few model runs: a Gaussian process of the model picks the next design to try.'
  description = ('Runs the model on a Latin hypercube design, fits a Gaussian process to the results, and '
                 'then picks each next design by maximizing an acquisition function (expected improvement '
                 'by default), which balances trying near the best design so far against exploring where '
                 'the Gaussian process is unsure. The Gaussian process is refitted after every run. Meant '
                 'for models that take minutes or hours per run and have a handful of inputs; it runs one '
                 'model at a time. Writes solution.csv (the optimizer path), evaluations.csv (every run) '
                 'and best.csv (the best model run). The optimizer\'s "final" row in solution.csv holds the '
                 'Gaussian process\'s estimate of the objective there, not a model value.')
  steps = ('optimize', 'best', 'writeSolution')
  skeleton = 'bayesianOptimization.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Design variables', 'bounds', start=False,
                  help='Each input the optimizer may change, with its bounds.'),
            cls.outputsField(),
            field('objective', 'Objective', 'text', source='outputs',
                  help='The output to optimize (one of the model outputs).'),
            field('goal', 'Goal', 'choice', default='min',
                  choices=[{'value': 'min', 'label': 'Minimize'}, {'value': 'max', 'label': 'Maximize'}]),
            cls.constantsField(),
            field('initialSamples', 'Initial design', 'int', default=10, min=2,
                  help='Latin hypercube runs before the first Gaussian process; about 5 to 10 per input.'),
            field('limit', 'Run limit', 'int', default=30, min=1,
                  help='Largest number of runs the optimizer adds after the initial design.'),
            field('acquisition', 'Acquisition', 'choice', default='ExpectedImprovement', choices=ACQUISITIONS,
                  help='How the next design is picked. Expected improvement is a sound default.'),
            cls.seedField(), cls.workingDirField('bayesianOptimization')]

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
                     constants=None, initialSamples=10, limit=30, acquisition='ExpectedImprovement', seed=42,
                     workingDir='bayesianOptimization', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, design variables {'name', 'lower', 'upper'}
      @ In, outputs, list, output names
      @ In, objective, str, output to optimize
      @ In, goal, str, 'min' or 'max'
      @ In, constants, list, fixed inputs
      @ In, initialSamples, int, size of the initial Latin hypercube design
      @ In, limit, int, runs added by the optimizer
      @ In, acquisition, str, acquisition function
      @ In, seed, int, random seed
      @ In, workingDir, str, results folder
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    deck = WorkflowTemplate.createWorkflow(self, **kwargs)
    names = [v['name'] for v in variables]
    self._setText(deck, 'RunInfo/WorkingDir', workingDir)
    self._setGroup(deck, 'inputVariables', names)
    self._setGroup(deck, 'outputVariables', outputs)
    self._setModel(deck, model, names + [c['name'] for c in constants or []], outputs, workingDir)
    solution = ', '.join(names + [objective, 'accepted', 'solutionValue'])
    self._setText(deck, "DataObjects/PointSet[@name='solutionData']/Output", solution)
    selector = deck.find("Models/PostProcessor[@name='bestRun']")
    self._setText(selector, 'target', objective)
    self._setText(selector, 'criterion', goal)
    rom = deck.find("Models/ROM[@name='surrogate']")
    self._setText(rom, 'Features', ', '.join(names))
    self._setText(rom, 'Target', objective)
    self._setText(rom, 'random_state', seed)
    dists = deck.find('Distributions')
    design = deck.find('Samplers/Stratified')
    self._setText(design, 'samplerInit/initialSeed', seed)
    opt = deck.find('Optimizers/BayesianOptimizer')
    self._setText(opt, 'objective', objective)
    self._setText(opt, 'samplerInit/limit', limit)
    self._setText(opt, 'samplerInit/initialSeed', seed)
    self._setText(opt, 'samplerInit/type', goal)
    anchor = list(opt).index(opt.find('TargetEvaluation'))
    for k, var in enumerate(variables):
      dist = xmlUtils.newNode('Uniform', attrib={'name': f'{var["name"]}_dist'})
      dist.append(xmlUtils.newNode('lowerBound', text=self._num(var['lower'])))
      dist.append(xmlUtils.newNode('upperBound', text=self._num(var['upper'])))
      dists.append(dist)
      # the initial design: a Latin hypercube with initialSamples strata in each input
      node = xmlUtils.newNode('variable', attrib={'name': var['name']})
      node.append(xmlUtils.newNode('distribution', text=f'{var["name"]}_dist'))
      node.append(xmlUtils.newNode('grid', attrib={'construction': 'equal', 'steps': str(initialSamples),
                                                   'type': 'CDF'}, text='0 1'))
      design.append(node)
      node = xmlUtils.newNode('variable', attrib={'name': var['name']})
      node.append(xmlUtils.newNode('distribution', text=f'{var["name"]}_dist'))
      opt.insert(anchor + k, node)
    self._addConstants(design, constants)
    for k, const in enumerate(constants or []):
      opt.insert(anchor + len(variables) + k,
                 xmlUtils.newNode('constant', attrib={'name': const['name']}, text=self._num(const['value'])))
    function = xmlUtils.newNode(acquisition)
    function.append(xmlUtils.newNode('optimizationMethod', text='differentialEvolution'))
    function.append(xmlUtils.newNode('seedingCount', text='30'))
    opt.find('Acquisition').append(function)
    # where the model was run (color: objective), and the objective of each run
    if len(names) > 1:
      panels = [{'type': 'scatter', 'x': f'evaluations|Input|{names[0]}', 'y': f'evaluations|Input|{names[1]}',
                 'xlabel': names[0], 'ylabel': names[1],
                 'nodes': {'colorMap': f'evaluations|Output|{objective}', 'cmap': 'cool'}}]
    else:
      panels = [{'type': 'scatter', 'x': f'evaluations|Input|{names[0]}', 'y': f'evaluations|Output|{objective}',
                 'xlabel': names[0], 'ylabel': objective}]
    self._addPlots(deck, [('evaluations', 'Model runs (initial design and the optimizer)', panels)])
    return deck

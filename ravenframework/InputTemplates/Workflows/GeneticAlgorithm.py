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
  Workflow template: optimization by a genetic algorithm. One objective runs RAVEN's GeneticAlgorithm;
  two or more run MultiObjectiveGeneticAlgorithm with NSGA-II and give the Pareto front.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re

from ...utils import xmlUtils
from .WorkflowTemplate import WorkflowTemplate, WorkflowInputError, field


class GeneticAlgorithm(WorkflowTemplate):
  """ Single- or multi-objective optimization by a real-coded genetic algorithm. """
  wid = 'geneticAlgorithm'
  title = 'Optimize with a genetic algorithm'
  category = 'Optimization'
  summary = 'Search the design space with a population; one objective or a Pareto front of several.'
  description = ('Evolves a population of designs, drawn uniformly within the bounds, with tournament '
                 'selection, simulated binary crossover and polynomial mutation (the real-coded operators '
                 'for bounded continuous variables). With one objective it keeps the fittest designs; with '
                 'two or more it runs NSGA-II (non-dominated rank, then crowding distance) and the last '
                 'generation approximates the Pareto front. Needs no gradients and tolerates noisy or '
                 'multimodal models, at the cost of many more model runs than gradient descent. Writes '
                 'solution.csv (every generation) and evaluations.csv (every model run).')
  steps = ('optimize', 'writeSolution')
  skeleton = 'geneticAlgorithm.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Design variables', 'bounds', start=False,
                  help='Each input the algorithm may change, with its bounds.'),
            cls.outputsField(),
            field('objectives', 'Objectives', 'names', source='outputs',
                  help='One output for a single-objective search, two or more for a Pareto front (NSGA-II).'),
            field('goals', 'Goals', 'text', default='min',
                  help='min or max for each objective, comma-separated in the same order; one value applies '
                       'to all of them.'),
            cls.constantsField(),
            field('populationSize', 'Population', 'int', default=20, min=4,
                  help='Designs per generation. Larger populations explore more and cost more runs.'),
            field('generations', 'Generations', 'int', default=30, min=1,
                  help='Number of generations; the model runs about population x generations times.'),
            cls.seedField(), cls.batchField(), cls.workingDirField('geneticAlgorithm')]

  @classmethod
  def resolve(cls, values):
    """
      Also checks that the objectives are outputs and reads one goal per objective.
      @ In, values, dict, answers
      @ Out, resolved, dict, checked answers
    """
    resolved = super().resolve(values)
    missing = [o for o in resolved['objectives'] if o not in resolved['outputs']]
    if missing:
      raise WorkflowInputError('objectives', f'{", ".join(missing)} not among the model outputs '
                                             f'({", ".join(resolved["outputs"])}).')
    goals = [g.lower() for g in re.split(r'[,\s]+', resolved['goals']) if g]
    if len(goals) == 1:
      goals = goals * len(resolved['objectives'])
    if len(goals) != len(resolved['objectives']) or any(g not in ('min', 'max') for g in goals):
      raise WorkflowInputError('goals', f'give min or max for each of the {len(resolved["objectives"])} '
                                        f'objectives, or one for all; got "{resolved["goals"]}".')
    resolved['goals'] = goals
    return resolved

  def createWorkflow(self, model=None, variables=None, outputs=None, objectives=None, goals=None,
                     constants=None, populationSize=20, generations=30, seed=42, batchSize=1,
                     workingDir='geneticAlgorithm', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, design variables {'name', 'lower', 'upper'}
      @ In, outputs, list, output names
      @ In, objectives, list, outputs to optimize
      @ In, goals, list, 'min' or 'max' per objective
      @ In, constants, list, fixed inputs
      @ In, populationSize, int, designs per generation
      @ In, generations, int, number of generations
      @ In, seed, int, random seed
      @ In, batchSize, int, parallel runs
      @ In, workingDir, str, results folder
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    deck = WorkflowTemplate.createWorkflow(self, **kwargs)
    names = [v['name'] for v in variables]
    multi = len(objectives) > 1
    optType = 'MultiObjectiveGeneticAlgorithm' if multi else 'GeneticAlgorithm'
    self._setText(deck, 'RunInfo/WorkingDir', workingDir)
    self._setText(deck, 'RunInfo/batchSize', batchSize)
    self._setGroup(deck, 'inputVariables', names)
    self._setGroup(deck, 'outputVariables', outputs)
    self._setModel(deck, model, names + [c['name'] for c in constants or []], outputs, workingDir)
    # what the optimizer writes for each design of each generation
    if multi:
      extra = ['age', 'batchId', 'rank', 'CD'] + [f'FitnessEvaluation_{o}' for o in objectives] + ['accepted']
    else:
      extra = ['age', 'batchId', 'fitness', 'iteration', 'accepted']
    self._setText(deck, "DataObjects/PointSet[@name='solutionData']/Output", ', '.join(names + objectives + extra))
    step = deck.find("Steps/MultiRun[@name='optimize']")
    step.set('re-seeding', str(seed))   # RAVEN's step re-seeding replaces the sampler seeds: keep runs repeatable
    step.find('Optimizer').set('type', optType)
    # bounds become uniform distributions, shared by the initial population and the optimizer
    dists = deck.find('Distributions')
    population = deck.find('Samplers/MonteCarlo')
    self._setText(population, 'samplerInit/limit', populationSize)
    self._setText(population, 'samplerInit/initialSeed', seed)
    for var in variables:
      dist = xmlUtils.newNode('Uniform', attrib={'name': f'{var["name"]}_dist'})
      dist.append(xmlUtils.newNode('lowerBound', text=self._num(var['lower'])))
      dist.append(xmlUtils.newNode('upperBound', text=self._num(var['upper'])))
      dists.append(dist)
      node = xmlUtils.newNode('variable', attrib={'name': var['name']})
      node.append(xmlUtils.newNode('distribution', text=f'{var["name"]}_dist'))
      population.append(node)
    self._addConstants(population, constants)
    deck.find('Optimizers').append(self._optimizer(optType, variables, objectives, goals, constants,
                                                   populationSize, generations, seed))
    if multi:
      # the fronts of every generation, colored by generation: the last is the Pareto front
      panels = [{'type': 'scatter', 'x': f'solutionData|Output|{objectives[0]}', 'y': f'solutionData|Output|{o}',
                 'xlabel': objectives[0], 'ylabel': o,
                 'nodes': {'colorMap': 'solutionData|Output|batchId', 'cmap': 'cool'}} for o in objectives[1:4]]
      self._addPlots(deck, [('pareto', 'Designs of every generation (color: generation)', panels)])
    else:
      panels = [{'type': 'scatter', 'x': 'solutionData|Output|iteration', 'y': f'solutionData|Output|{objectives[0]}',
                 'xlabel': 'generation', 'ylabel': objectives[0]}]
      self._addPlots(deck, [('convergence', 'The population of every generation', panels)])
    return deck

  def _optimizer(self, optType, variables, objectives, goals, constants, populationSize, generations, seed):
    """
      The optimizer node.
      @ In, optType, str, GeneticAlgorithm or MultiObjectiveGeneticAlgorithm
      @ In, variables, list, design variables
      @ In, objectives, list, outputs to optimize
      @ In, goals, list, 'min' or 'max' per objective
      @ In, constants, list, fixed inputs
      @ In, populationSize, int, designs per generation
      @ In, generations, int, number of generations
      @ In, seed, int, random seed
      @ Out, opt, xml.etree.ElementTree.Element, the optimizer
    """
    multi = optType == 'MultiObjectiveGeneticAlgorithm'
    opt = xmlUtils.newNode(optType, attrib={'name': 'optimizer', **({'type': 'NSGA-II'} if multi else {})})
    init = xmlUtils.newNode('samplerInit')
    init.append(xmlUtils.newNode('limit', text=str(generations)))
    init.append(xmlUtils.newNode('initialSeed', text=str(seed)))
    init.append(xmlUtils.newNode('writeSteps', text='every'))
    init.append(xmlUtils.newNode('type', text=', '.join(goals)))
    opt.append(init)
    params = xmlUtils.newNode('GAparams')
    params.append(xmlUtils.newNode('populationSize', text=str(populationSize)))
    params.append(xmlUtils.newNode('parentSelection', text='tournamentSelection'))
    reproduction = xmlUtils.newNode('reproduction')
    crossover = xmlUtils.newNode('crossover', attrib={'type': 'sbxCrossover'})
    crossover.append(xmlUtils.newNode('crossoverProb', text='0.9'))
    mutation = xmlUtils.newNode('mutation', attrib={'type': 'polynomialMutator'})
    # the usual 1 / (number of variables) mutation rate
    mutation.append(xmlUtils.newNode('mutationProb', text=self._num(round(1.0 / len(variables), 4))))
    reproduction.append(crossover)
    reproduction.append(mutation)
    params.append(reproduction)
    params.append(xmlUtils.newNode('fitness', attrib={'type': 'feasibleFirst'}))
    params.append(xmlUtils.newNode('survivorSelection', text='rankNcrowdingBased' if multi else 'fitnessBased'))
    opt.append(params)
    for var in variables:
      node = xmlUtils.newNode('variable', attrib={'name': var['name']})
      node.append(xmlUtils.newNode('distribution', text=f'{var["name"]}_dist'))
      opt.append(node)
    self._addConstants(opt, constants)
    opt.append(xmlUtils.newNode('objective', text=', '.join(objectives)))
    opt.append(xmlUtils.newNode('TargetEvaluation', attrib={'class': 'DataObjects', 'type': 'PointSet'},
                                text='evaluations'))
    opt.append(xmlUtils.newNode('Sampler', attrib={'class': 'Samplers', 'type': 'MonteCarlo'},
                                text='initialPopulation'))
    return opt

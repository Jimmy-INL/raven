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
  Workflow template: forward uncertainty propagation by sampling (Monte Carlo or Latin hypercube), with
  the statistics of every output.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from .WorkflowTemplate import WorkflowTemplate, field

# BasicStatistics metrics of the skeleton, as (prefix, percentile level or '')
STATISTICS = [('mean', ''), ('sigma', ''), ('vc', ''), ('skew', ''), ('kurt', ''), ('median', ''),
              ('percentile', '5'), ('percentile', '95'), ('min', ''), ('max', '')]


def statisticNames(outputs):
  """
    Names BasicStatistics gives the scalar statistics of the skeleton.
    @ In, outputs, list, output names
    @ Out, names, list, e.g. mean_ans, percentile_5_ans
  """
  return [f'{prefix}_{level + "_" if level else ""}{out}' for out in outputs for prefix, level in STATISTICS]


class UncertaintyPropagation(WorkflowTemplate):
  """ Sampling-based uncertainty propagation with output statistics. """
  wid = 'uncertaintyPropagation'
  title = 'Uncertainty propagation'
  category = 'Uncertainty quantification'
  summary = 'Sample the uncertain inputs and report the statistics of every output.'
  description = ('Draws samples of the uncertain inputs from their distributions (Monte Carlo or Latin '
                 'hypercube), runs the model for each, and computes the mean, standard deviation, '
                 'coefficient of variation, skewness, kurtosis, median, 5th and 95th percentiles, minimum '
                 'and maximum of every output, with their standard errors. Writes samples.csv and '
                 'statistics.csv in the results folder. '
                 'With a time variable, the outputs are histories and every statistic is a history too '
                 '(<name>.csv lists <name>_0.csv, which has a row per time).')
  steps = ('sample', 'statistics', 'writeSamples')
  skeleton = 'uncertaintyPropagation.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Uncertain inputs', 'variables',
                  help='Each input the model reads, with the distribution of its uncertainty.'),
            cls.outputsField(),
            cls.constantsField(),
            cls.samplingField(),
            field('samples', 'Samples', 'int', default=100, min=2,
                  help='Number of model runs. The statistical error shrinks as 1/sqrt(samples).'),
            cls.pivotField(), cls.seedField(), cls.batchField(), cls.workingDirField('uq')]

  def createWorkflow(self, model=None, variables=None, outputs=None, constants=None, sampling='MonteCarlo',
                     samples=100, seed=42, batchSize=1, workingDir='uq', pivot='', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, uncertain inputs
      @ In, outputs, list, output names
      @ In, constants, list, fixed inputs
      @ In, sampling, str, 'MonteCarlo' or 'LHS'
      @ In, samples, int, number of samples
      @ In, pivot, str, optional, the time variable of history outputs ('' for scalar outputs)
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
    self._setGroup(deck, 'statisticVariables', statisticNames(outputs))
    self._setModel(deck, model, names + [c['name'] for c in constants or []], outputs, workingDir)
    for metric in deck.find("Models/PostProcessor[@name='statisticsPP']"):
      self._setList(metric, outputs)
    self._addDistributions(deck, variables)
    samplerType = self._addSampler(deck, 'sampler', sampling, variables, constants, samples, seed)
    self._setStepSampler(deck, 'sample', 'sampler', samplerType)
    if pivot:
      self._makeTimeDependent(deck, pivot, ['samples', 'statisticsData'], ['statisticsPP'])
    if pivot:
      # each output over time: the mean and the 5-95% band, and every run's history
      stat = [{'type': 'line', 'x': f'statisticsData|Output|{pivot}', 'y': f'statisticsData|Output|{p}_{o}',
               'xlabel': pivot, 'ylabel': o} for o in outputs[:3] for p in ('mean', 'percentile_5', 'percentile_95')]
      runs = [{'type': 'line', 'x': f'samples|Output|{pivot}', 'y': f'samples|Output|{o}', 'xlabel': pivot, 'ylabel': o}
              for o in outputs[:9]]
      plots = [(f'statistics_{o}', f'{o}: mean and 5th, 95th percentiles', stat[3 * k:3 * k + 3], True)
               for k, o in enumerate(outputs[:3])] + [('histories', 'Every run', runs)]
    else:
      plots = [('distributions', 'Output distributions',
                [{'type': 'histogram', 'x': f'samples|Output|{o}', 'xlabel': o, 'ylabel': 'runs', 'nodes': {'bins': 20}}
                 for o in outputs[:9]])]
    self._addPlots(deck, plots)
    return deck

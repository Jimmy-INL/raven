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
  Workflow template: sampling-based sensitivity of every output to every input (linear regression
  sensitivity, normalized sensitivity, Pearson and Spearman correlation).

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from .WorkflowTemplate import WorkflowTemplate, field

SCALARS = ('mean', 'sigma')                           # one value per output
MATRICES = ('sen', 'nsen', 'pearson', 'spearman')     # one value per output and input


def sensitivityNames(outputs, inputs):
  """
    Names BasicStatistics gives the metrics of the skeleton.
    @ In, outputs, list, output names
    @ In, inputs, list, input names
    @ Out, names, list, e.g. mean_ans, sen_ans_x1
  """
  return [f'{p}_{out}' for out in outputs for p in SCALARS] + \
         [f'{p}_{out}_{inp}' for p in MATRICES for out in outputs for inp in inputs]


class Sensitivity(WorkflowTemplate):
  """ Sampling-based sensitivity analysis. """
  wid = 'sensitivity'
  title = 'Sensitivity analysis'
  category = 'Sensitivity analysis'
  summary = 'Rank which inputs drive each output, from a set of model runs.'
  description = ('Samples the inputs (Monte Carlo or Latin hypercube), runs the model, and computes for '
                 'every output and input pair the linear sensitivity (regression slope), the normalized '
                 'sensitivity (slope scaled by the means), and the Pearson and Spearman correlations, plus '
                 'the mean and standard deviation of each output. Spearman also catches monotonic '
                 'nonlinear effects. Writes samples.csv and sensitivity.csv in the results folder. '
                 'With a time variable, the outputs are histories and every statistic is a history too '
                 '(<name>.csv lists <name>_0.csv, which has a row per time).')
  steps = ('sample', 'sensitivities', 'writeSamples')
  skeleton = 'sensitivity.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Inputs', 'variables',
                  help='Each input to rank, with the range or distribution it varies over.'),
            cls.outputsField(),
            cls.constantsField(),
            cls.samplingField(default='LHS'),
            field('samples', 'Samples', 'int', default=200, min=4,
                  help='Number of model runs; use at least ten times the number of inputs.'),
            cls.pivotField(), cls.seedField(), cls.batchField(), cls.workingDirField('sensitivity')]

  def createWorkflow(self, model=None, variables=None, outputs=None, constants=None, sampling='LHS',
                     samples=200, seed=42, batchSize=1, workingDir='sensitivity', pivot='', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, inputs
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
    self._setGroup(deck, 'sensitivityVariables', sensitivityNames(outputs, names))
    self._setModel(deck, model, names + [c['name'] for c in constants or []], outputs, workingDir)
    for metric in deck.find("Models/PostProcessor[@name='sensitivityPP']"):
      if metric.find('targets') is None:
        self._setList(metric, outputs)
      else:
        self._setList(metric.find('targets'), outputs)
        self._setList(metric.find('features'), names)
    self._addDistributions(deck, variables)
    samplerType = self._addSampler(deck, 'sampler', sampling, variables, constants, samples, seed)
    self._setStepSampler(deck, 'sample', 'sampler', samplerType)
    if pivot:
      self._makeTimeDependent(deck, pivot, ['samples', 'sensitivityData'], ['sensitivityPP'])
    pairs = [(o, n) for o in outputs for n in names][:9]
    if pivot:
      # the correlation of each output with each input, at each time
      panels = [{'type': 'line', 'x': f'sensitivityData|Output|{pivot}', 'y': f'sensitivityData|Output|pearson_{o}_{n}',
                 'xlabel': pivot, 'ylabel': f'Pearson {o}, {n}'} for o, n in pairs]
      self._addPlots(deck, [('correlations', 'Correlation of each output with each input over time', panels)])
    else:
      panels = [{'type': 'scatter', 'x': f'samples|Input|{n}', 'y': f'samples|Output|{o}', 'xlabel': n, 'ylabel': o}
                for o, n in pairs]
      self._addPlots(deck, [('scatter', 'Each output against each input', panels)])
    return deck

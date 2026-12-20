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
  Workflow template: a design of experiments (Latin hypercube or Monte Carlo) written to a CSV file,
  without running a model; e.g. the test matrix for an experiment or for a code run elsewhere.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from .WorkflowTemplate import WorkflowTemplate, field


class DesignOfExperiments(WorkflowTemplate):
  """ A sampled design of experiments, written as a table. """
  wid = 'designOfExperiments'
  title = 'Design of experiments'
  category = 'Design of experiments'
  summary = 'Generate a space-filling set of input points, without running a model.'
  description = ('Samples the inputs from their ranges or distributions (Latin hypercube by default, or '
                 'Monte Carlo) and writes the points to design.csv in the results folder: one row per '
                 'experiment or code run. No model is needed; RAVEN passes the samples through a Dummy '
                 'model.')
  steps = ('sample', 'writeDesign')
  skeleton = 'designOfExperiments.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [field('variables', 'Inputs', 'variables',
                  help='Each input of the design, with its range (Uniform) or distribution.'),
            cls.samplingField(default='LHS'),
            field('samples', 'Points', 'int', default=20, min=1, help='Number of points in the design.'),
            cls.seedField(), cls.workingDirField('design')]

  def createWorkflow(self, variables=None, sampling='LHS', samples=20, seed=42, workingDir='design', **kwargs):
    """
      @ In, variables, list, inputs
      @ In, sampling, str, 'MonteCarlo' or 'LHS'
      @ In, samples, int, number of points
      @ In, seed, int, random seed
      @ In, workingDir, str, results folder
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    deck = WorkflowTemplate.createWorkflow(self, **kwargs)
    self._setText(deck, 'RunInfo/WorkingDir', workingDir)
    self._setGroup(deck, 'inputVariables', [v['name'] for v in variables])
    self._addDistributions(deck, variables)
    samplerType = self._addSampler(deck, 'sampler', sampling, variables, None, samples, seed)
    self._setStepSampler(deck, 'sample', 'sampler', samplerType)
    names = [v['name'] for v in variables]
    if len(names) == 1:
      panels = [{'type': 'histogram', 'x': f'designData|Input|{names[0]}', 'xlabel': names[0], 'ylabel': 'points'}]
    else:
      panels = [{'type': 'scatter', 'x': f'designData|Input|{names[0]}', 'y': f'designData|Input|{n}',
                 'xlabel': names[0], 'ylabel': n} for n in names[1:10]]
    self._addPlots(deck, [('design', 'Design points', panels)])
    return deck

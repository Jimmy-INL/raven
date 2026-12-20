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
  Workflow template: train a surrogate (reduced-order model) on sampled model runs, score it against
  the model on new points, and save it to a file that later studies can load.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from ...utils import xmlUtils
from .WorkflowTemplate import WorkflowTemplate, field

# surrogate types offered, as (RAVEN ROM subType, label, extra nodes)
SURROGATES = [
  ('GaussianProcessRegressor', 'Gaussian process (kriging)', {}),
  ('SVR', 'Support vector regression', {'kernel': 'rbf', 'C': '50.0', 'tol': '1e-6'}),
  ('KNeighborsRegressor', 'k-nearest neighbors', {'n_neighbors': '5'}),
  ('LinearRegression', 'Linear regression', {}),
  ('NDinvDistWeight', 'Inverse-distance weighting', {'p': '3'}),
]
METRICS = ('r2', 'mae', 'mse')


def scoreNames(outputs):
  """
    Names the Metric postprocessor gives the scores: <metric>_<target side>_<feature side>, with the
    '|' of each side replaced by '_'.
    @ In, outputs, list, output names
    @ Out, names, list, e.g. r2_validationSurrogate_Output_ans_validationModel_Output_ans
  """
  return [f'{m}_validationSurrogate_Output_{o}_validationModel_Output_{o}' for m in METRICS for o in outputs]


class SurrogateTraining(WorkflowTemplate):
  """ Surrogate training, validation and export. """
  wid = 'surrogateTraining'
  title = 'Train a surrogate model (ROM)'
  category = 'Surrogate models'
  summary = 'Fit a fast surrogate to model runs, score it on new points, and save it.'
  description = ('Runs the model on a training design (Latin hypercube or Monte Carlo), trains the chosen '
                 'surrogate on it, then evaluates the model and the surrogate at the same new random '
                 'points and scores the surrogate (R2, mean absolute error, mean squared error per '
                 'output). Writes training.csv, validation_model.csv, validation_surrogate.csv and '
                 'score.csv, and saves the trained surrogate as surrogate.pk in the results folder.')
  steps = ('sampleModel', 'train', 'validateModel', 'validateSurrogate', 'score', 'exportSurrogate', 'writeData')
  skeleton = 'surrogateTraining.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.modelField(),
            field('variables', 'Inputs', 'variables',
                  help='The surrogate\'s inputs, with the range or distribution they are sampled from.'),
            cls.outputsField(),
            cls.constantsField(),
            field('surrogate', 'Surrogate type', 'choice', default='GaussianProcessRegressor',
                  choices=[{'value': s, 'label': lab} for s, lab, _ in SURROGATES],
                  help='Gaussian processes suit smooth responses with up to a few hundred runs.'),
            cls.samplingField(default='LHS', name='trainingSampling', label='Training design'),
            field('trainingSamples', 'Training runs', 'int', default=50, min=3,
                  help='Model runs the surrogate learns from.'),
            field('validationSamples', 'Validation runs', 'int', default=20, min=2,
                  help='New model runs, at random points, to score the surrogate.'),
            cls.seedField(), cls.batchField(), cls.workingDirField('surrogate')]

  def createWorkflow(self, model=None, variables=None, outputs=None, constants=None,
                     surrogate='GaussianProcessRegressor', trainingSampling='LHS', trainingSamples=50,
                     validationSamples=20, seed=42, batchSize=1, workingDir='surrogate', **kwargs):
    """
      @ In, model, dict, {'file'}
      @ In, variables, list, inputs
      @ In, outputs, list, output names
      @ In, constants, list, fixed inputs
      @ In, surrogate, str, ROM subType
      @ In, trainingSampling, str, 'MonteCarlo' or 'LHS'
      @ In, trainingSamples, int, training runs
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
    rom.set('subType', surrogate)
    self._setList(rom.find('Features'), names)
    self._setList(rom.find('Target'), outputs)
    for tag, text in dict((s, extra) for s, _, extra in SURROGATES)[surrogate].items():
      rom.append(xmlUtils.newNode(tag, text=text))
    score = deck.find("Models/PostProcessor[@name='scorePP']")
    self._setList(score.find('Features'), [f'validationModel|Output|{o}' for o in outputs])
    self._setList(score.find('Targets'), [f'validationSurrogate|Output|{o}' for o in outputs])
    self._addDistributions(deck, variables)
    trainType = self._addSampler(deck, 'trainingSampler', trainingSampling, variables, constants,
                                 trainingSamples, seed)
    self._setStepSampler(deck, 'sampleModel', 'trainingSampler', trainType)
    # a different seed, so the validation points are not the training points
    self._addSampler(deck, 'validationSampler', 'MonteCarlo', variables, constants, validationSamples, seed + 1)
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

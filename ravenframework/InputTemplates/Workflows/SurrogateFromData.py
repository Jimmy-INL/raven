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
  Workflow template: train a surrogate on existing data (a CSV), score it by k-fold cross-validation.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from ...utils import xmlUtils
from .WorkflowTemplate import WorkflowTemplate, WorkflowInputError, field
from .SurrogateTraining import SURROGATES, METRICS


class SurrogateFromData(WorkflowTemplate):
  """ Surrogate training on a CSV of existing runs, with k-fold cross-validation, and export. """
  wid = 'surrogateFromData'
  title = 'Train a surrogate from data'
  category = 'Surrogate models'
  summary = 'Fit a surrogate to runs you already have (a CSV), cross-validate it, and save it.'
  description = ('Loads a CSV of existing runs (experiments, another code, an earlier study), scores the '
                 'chosen surrogate by k-fold cross-validation (it is trained on all folds but one and '
                 'scored on the one left out, once per fold: R2, mean absolute error, mean squared error '
                 'per output), then trains it on all the rows and saves it. No model runs. Writes '
                 'cv_scores.csv (one row per fold) and surrogate.pk in the results folder.')
  steps = ('load', 'crossValidate', 'train', 'exportSurrogate')
  skeleton = 'surrogateFromData.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.dataField(),
            field('inputs', 'Inputs', 'names', help='The CSV columns the surrogate takes as inputs.'),
            field('outputs', 'Outputs', 'names', help='The CSV columns the surrogate predicts.'),
            field('surrogate', 'Surrogate type', 'choice', default='GaussianProcessRegressor',
                  choices=[{'value': s, 'label': lab} for s, lab, _ in SURROGATES],
                  help='Gaussian processes suit smooth responses with up to a few hundred rows.'),
            field('folds', 'Cross-validation folds', 'int', default=5, min=2,
                  help='The rows are split into this many folds; each is held out once. Needs at least as '
                       'many rows as folds.'),
            cls.seedField(), cls.workingDirField('surrogateFromData')]

  @classmethod
  def resolve(cls, values):
    """
      Also checks that no column is both an input and an output.
      @ In, values, dict, answers
      @ Out, resolved, dict, checked answers
    """
    resolved = super().resolve(values)
    both = [n for n in resolved['outputs'] if n in resolved['inputs']]
    if both:
      raise WorkflowInputError('outputs', f'{", ".join(both)} cannot be both an input and an output.')
    return resolved

  def createWorkflow(self, data=None, inputs=None, outputs=None, surrogate='GaussianProcessRegressor', folds=5,
                     seed=42, workingDir='surrogateFromData', **kwargs):
    """
      @ In, data, str, CSV file relative to the deck folder
      @ In, inputs, list, input columns
      @ In, outputs, list, output columns
      @ In, surrogate, str, ROM subType
      @ In, folds, int, cross-validation folds
      @ In, seed, int, random seed of the fold split
      @ In, workingDir, str, results folder
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    deck = WorkflowTemplate.createWorkflow(self, **kwargs)
    self._setText(deck, 'RunInfo/WorkingDir', workingDir)
    self._setGroup(deck, 'inputVariables', inputs)
    self._setGroup(deck, 'outputVariables', outputs)
    # the names CrossValidation gives its scores: cv_<metric>_<output>
    self._setGroup(deck, 'scoreVariables', [f'cv_{m}_{o}' for m in METRICS for o in outputs])
    self._setText(deck, "Files/Input[@name='dataFile']", self._relPath(data, workingDir))
    extra = dict((s, nodes) for s, _, nodes in SURROGATES)[surrogate]
    for rom in deck.findall('Models/ROM'):
      rom.set('subType', surrogate)
      self._setList(rom.find('Features'), inputs)
      self._setList(rom.find('Target'), outputs)
      for tag, text in extra.items():
        rom.append(xmlUtils.newNode(tag, text=text))
    cv = deck.find("Models/PostProcessor[@name='crossValidation']/SciKitLearn")
    self._setText(cv, 'n_splits', folds)
    self._setText(cv, 'random_state', seed)
    panels = [{'type': 'scatter', 'x': 'scoreData|Input|RAVEN_CV_ID', 'y': f'scoreData|Output|cv_r2_{o}',
               'xlabel': 'fold', 'ylabel': f'R2 of {o}'} for o in outputs[:9]]
    self._addPlots(deck, [('crossValidation', 'R2 on each held-out fold', panels)])
    return deck

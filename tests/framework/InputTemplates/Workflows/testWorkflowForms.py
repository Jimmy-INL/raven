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
  Checks the forms of the workflow templates: the catalog is plain data, answers get their defaults,
  and a wrong answer is rejected with the name of its field instead of producing a broken deck.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, *[os.pardir] * 4)))
from ravenframework.InputTemplates import Workflows                       # pylint: disable=wrong-import-position
from ravenframework.InputTemplates.Workflows import WorkflowInputError    # pylint: disable=wrong-import-position
from ravenframework.InputTemplates.Workflows.WorkflowTemplate import FIELD_KINDS  # pylint: disable=wrong-import-position
from makeWorkflows import ANSWERS  # pylint: disable=wrong-import-position

results = {'pass': 0, 'fail': 0}


def check(condition, message):
  """
    @ In, condition, bool, what must hold
    @ In, message, str, what is checked
    @ Out, None
  """
  results['pass' if condition else 'fail'] += 1
  if not condition:
    print('FAILED:', message)


def rejects(wid, answers, field):
  """
    @ In, wid, str, workflow id
    @ In, answers, dict, answers
    @ In, field, str, field that must be named in the error
    @ Out, None
  """
  try:
    Workflows.build(wid, answers)
  except WorkflowInputError as err:
    check(err.field == field, f'{wid}: error names field {err.field}, expected {field} ({err})')
    return
  check(False, f'{wid}: {answers} was accepted; expected an error on {field}')


UNIFORM = [{'name': 'x', 'distribution': 'Uniform', 'params': {'lowerBound': 0, 'upperBound': 1}}]
BASE = {'model': 'model.py', 'variables': UNIFORM, 'outputs': ['y']}

# the catalog is plain data (a GUI receives it as JSON) and every field has a known kind
catalog = Workflows.catalog()
check(json.loads(json.dumps(catalog)) == catalog, 'catalog is JSON-serializable')
check([w['id'] for w in catalog] == list(Workflows.WORKFLOWS), 'catalog keeps the gallery order')
for info in catalog:
  check(all(f['kind'] in FIELD_KINDS for f in info['fields']), f'{info["id"]}: every field has a known kind')
  check(all(f['label'] and f['name'] for f in info['fields']), f'{info["id"]}: every field has a name and label')
  check(bool(info['title'] and info['category'] and info['summary'] and info['steps']), f'{info["id"]}: card text')

# defaults fill unanswered fields
deck = Workflows.build('uncertaintyPropagation', BASE)
check(deck.find('Samplers/MonteCarlo/samplerInit/limit').text == '100', 'default number of samples')
check(deck.find('RunInfo/WorkingDir').text == 'uq', 'default results folder')
check(deck.find('Models/ExternalModel').get('ModuleToLoad') == '../model', 'model path relative to the results folder')
lhs = Workflows.build('uncertaintyPropagation', dict(BASE, sampling='LHS', samples=7))
grid = lhs.find('Samplers/Stratified/variable/grid')
check(grid is not None and grid.get('steps') == '7' and grid.get('type') == 'CDF', 'LHS is a CDF-stratified grid')
check(Workflows.build('uncertaintyPropagation', dict(BASE, outputs='y, z')).find('Models/ExternalModel/outputs').text == 'y, z',
      'outputs given as a comma-separated string')

# wrong answers name their field
rejects('uncertaintyPropagation', {'variables': UNIFORM, 'outputs': ['y']}, 'model')
rejects('uncertaintyPropagation', dict(BASE, variables=[]), 'variables')
rejects('uncertaintyPropagation', dict(BASE, outputs=['2y']), 'outputs')
rejects('uncertaintyPropagation', dict(BASE, outputs=['y', 'y']), 'outputs')
rejects('uncertaintyPropagation', dict(BASE, samples=1), 'samples')
rejects('uncertaintyPropagation', dict(BASE, samples='many'), 'samples')
rejects('uncertaintyPropagation', dict(BASE, sampling='Sobol'), 'sampling')
rejects('uncertaintyPropagation', dict(BASE, colour='red'), 'colour')
rejects('uncertaintyPropagation', dict(BASE, variables=[{'name': 'x', 'distribution': 'Uniform',
                                                        'params': {'lowerBound': 1, 'upperBound': 0}}]), 'variables')
rejects('uncertaintyPropagation', dict(BASE, variables=[{'name': 'x', 'distribution': 'Normal',
                                                        'params': {'mean': 0, 'sigma': 0}}]), 'variables')
rejects('uncertaintyPropagation', dict(BASE, variables=[{'name': 'x', 'distribution': 'Gumbel'}]), 'variables')
rejects('sparseGridCollocation', dict(BASE, variables=[{'name': 'x', 'distribution': 'LogNormal'}]), 'variables')
rejects('surrogateTraining', dict(BASE, surrogate='DeepONet'), 'surrogate')
OPT = {'model': 'model.py', 'outputs': ['y'], 'objective': 'y',
       'variables': [{'name': 'x', 'lower': 0, 'upper': 1, 'initial': 0.5}]}
check(Workflows.build('optimization', OPT).find('Optimizers/GradientDescent/objective').text == 'y', 'objective set')
rejects('optimization', dict(OPT, objective='z'), 'objective')
rejects('optimization', dict(OPT, variables=[{'name': 'x', 'lower': 0, 'upper': 1, 'initial': 2}]), 'variables')
rejects('optimization', dict(OPT, variables=[{'name': 'x', 'lower': 1, 'upper': 0}]), 'variables')
check(Workflows.build('optimization', dict(OPT, variables=[{'name': 'x', 'lower': 0, 'upper': 4}]))
      .find("Optimizers/GradientDescent/variable[@name='x']/initial").text == '2', 'initial defaults to the middle')

GA = {'model': 'model.py', 'outputs': ['y', 'z'], 'objectives': ['y'],
      'variables': [{'name': 'x', 'lower': 0, 'upper': 1}]}
check(Workflows.build('geneticAlgorithm', GA).find('Optimizers/GeneticAlgorithm') is not None,
      'one objective gives a GeneticAlgorithm')
pareto = Workflows.build('geneticAlgorithm', dict(GA, objectives=['y', 'z'], goals='min, max'))
check(pareto.find('Optimizers/MultiObjectiveGeneticAlgorithm').get('type') == 'NSGA-II', 'two objectives give NSGA-II')
check(pareto.find('Optimizers/MultiObjectiveGeneticAlgorithm/samplerInit/type').text == 'min, max', 'one goal per objective')
check(Workflows.build('geneticAlgorithm', dict(GA, objectives=['y', 'z']))
      .find('Optimizers/MultiObjectiveGeneticAlgorithm/samplerInit/type').text == 'min, min', 'one goal applies to all')
rejects('geneticAlgorithm', dict(GA, objectives=['w']), 'objectives')
rejects('geneticAlgorithm', dict(GA, objectives=['y', 'z'], goals='min, max, min'), 'goals')
rejects('geneticAlgorithm', dict(GA, goals='lowest'), 'goals')
rejects('geneticAlgorithm', dict(GA, populationSize=2), 'populationSize')

SFD = {'data': 'runs.csv', 'inputs': 'a, b', 'outputs': 'c'}
sfd = Workflows.build('surrogateFromData', dict(SFD, surrogate='SVR', folds=4))
check(sfd.find("Files/Input[@name='dataFile']").text == '../runs.csv', 'data path relative to the results folder')
check(all(r.get('subType') == 'SVR' and r.find('Target').text == 'c' and r.find('kernel') is not None
          for r in sfd.findall('Models/ROM')), 'both ROMs (cross-validation and export) get the surrogate')
check(sfd.find('Models/PostProcessor/SciKitLearn/n_splits').text == '4', 'number of folds')
check(sfd.find("VariableGroups/Group[@name='scoreVariables']").text == 'cv_r2_c, cv_mae_c, cv_mse_c',
      'cross-validation score names')
rejects('surrogateFromData', dict(SFD, data=' '), 'data')
rejects('surrogateFromData', dict(SFD, outputs='c, a'), 'outputs')
rejects('surrogateFromData', dict(SFD, folds=1), 'folds')

CL = {'data': 'runs.csv', 'features': 'a, b'}
km = Workflows.build('clustering', dict(CL, clusters=4))
check(km.find('Models/PostProcessor/KDD/SKLtype').text == 'cluster|KMeans'
      and km.find('Models/PostProcessor/KDD/n_clusters').text == '4', 'k-means with the number of clusters')
gm = Workflows.build('clustering', dict(CL, method='GaussianMixture'))
check(gm.find('Models/PostProcessor/KDD/SKLtype').text == 'mixture|GMM'
      and gm.find('Models/PostProcessor/KDD/n_components').text == '3', 'Gaussian mixture with its components')
check(gm.find("VariableGroups/Group[@name='centerVariables']").text == 'a, b', 'centers declare the columns only')
rejects('clustering', dict(CL, clusters=1), 'clusters')
rejects('clustering', dict(CL, method='DBSCAN'), 'method')

UQT = dict(BASE, pivot='time')
uqt = Workflows.build('uncertaintyPropagation', UQT)
check(uqt.find("DataObjects/HistorySet[@name='samples']/options/pivotParameter").text == 'time'
      and uqt.find("DataObjects/HistorySet[@name='statisticsData']") is not None, 'a time variable makes HistorySets')
check(uqt.find("Steps/PostProcess/Input").get('type') == 'HistorySet', 'steps refer to the HistorySets')
check(uqt.find("Models/PostProcessor/pivotParameter").text == 'time', 'statistics at each time')
check(uqt.find('Models/ExternalModel/outputs').text.split(', ')[-1] == 'time', 'the model sets the time')
check(Workflows.build('sensitivity', UQT).find("Models/PostProcessor/pivotParameter").text == 'time',
      'time-dependent sensitivity')
check(Workflows.build('uncertaintyPropagation', BASE).find('DataObjects/HistorySet') is None, 'no time variable, no HistorySet')
check(Workflows.build('uncertaintyPropagation', dict(UQT, outputs=['time', 'y']))
      .find("VariableGroups/Group[@name='outputVariables']").text == 'y', 'the time variable is not an output')
rejects('uncertaintyPropagation', dict(BASE, pivot='y'), 'outputs')
rejects('uncertaintyPropagation', dict(BASE, pivot='x'), 'pivot')
rejects('uncertaintyPropagation', dict(BASE, pivot='2t'), 'pivot')

# every workflow ends with a plot step that writes its plots as PNG files
for wid, answers in ANSWERS.items():
  deck = Workflows.build(wid, answers)
  plots = deck.findall('OutStreams/Plot')
  check(deck.find('RunInfo/Sequence').text.split(', ')[-1] == 'plot' and plots
        and all(p.find('actions/how').text == 'png' for p in plots)
        and {o.text for o in deck.findall("Steps/IOStep[@name='plot']/Output")} == {p.get('name') for p in plots},
        f'{wid}: a last plot step writing PNGs')

BO = dict(GA, objective='y', initialSamples=6, limit=12)
del BO['objectives']
bo = Workflows.build('bayesianOptimization', BO)
check(bo.find('Optimizers/BayesianOptimizer/Acquisition/ExpectedImprovement') is not None,
      'expected improvement is the default acquisition')
check(all(g.get('steps') == '6' for g in bo.findall('Samplers/Stratified/variable/grid')),
      'initial design: one Latin hypercube stratum per initial sample')
check(bo.find("Models/ROM[@name='surrogate']/Target").text == 'y', 'the Gaussian process models the objective')
check(bo.find("Models/PostProcessor[@name='bestRun']/criterion").text == 'min'
      and bo.find('Steps/PostProcess/Input').text == 'evaluations', 'best.csv is the best model run')
check(Workflows.build('bayesianOptimization', dict(BO, goal='max', acquisition='LowerConfidenceBound'))
      .find('Optimizers/BayesianOptimizer/Acquisition/LowerConfidenceBound') is not None, 'acquisition choice')
rejects('bayesianOptimization', dict(BO, objective='w'), 'objective')
rejects('bayesianOptimization', dict(BO, acquisition='Thompson'), 'acquisition')
rejects('bayesianOptimization', dict(BO, initialSamples=1), 'initialSamples')

try:
  Workflows.get('nope')
  check(False, 'unknown workflow id accepted')
except KeyError:
  check(True, 'unknown workflow id rejected')

print(results)
sys.exit(results['fail'])

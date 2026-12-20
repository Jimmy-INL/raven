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
  Builds one deck per workflow template (ravenframework/InputTemplates/Workflows) for small analytic
  models, next to this script. The decks are then run by the tests in this folder.
  The Ishigami function (x1, x2, x3 uniform on [-pi, pi]) is the standard UQ and sensitivity benchmark;
  its mean is 3.5 and its variance 13.84. The Beale function has its minimum 0 at (3, 0.5). ZDT1 (x_i on
  [0, 1]) has the Pareto front obj2 = 1 - sqrt(obj1), reached when x2 = x3 = 0.
  tensor_poly, prod(1 + x_i), is a polynomial the sparse-grid expansion reproduces exactly.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, *[os.pardir] * 4)))
from ravenframework.InputTemplates import Workflows   # pylint: disable=wrong-import-position

ISHIGAMI = '../../AnalyticModels/ishigami.py'
UNIFORM_PI = [{'name': f'x{i}', 'distribution': 'Uniform', 'params': {'lowerBound': -math.pi, 'upperBound': math.pi}}
              for i in (1, 2, 3)]

ANSWERS = {
  'uncertaintyPropagation': {'model': ISHIGAMI, 'variables': UNIFORM_PI, 'outputs': 'ans', 'samples': 200,
                             'sampling': 'LHS', 'workingDir': 'UncertaintyPropagation'},
  'sensitivity': {'model': ISHIGAMI, 'variables': UNIFORM_PI, 'outputs': 'ans', 'samples': 200,
                  'workingDir': 'Sensitivity'},
  'designOfExperiments': {'variables': UNIFORM_PI[:2] + [{'name': 'x3', 'distribution': 'Normal',
                                                          'params': {'mean': 0, 'sigma': 1}}],
                          'samples': 10, 'workingDir': 'DesignOfExperiments'},
  'surrogateTraining': {'model': ISHIGAMI, 'variables': UNIFORM_PI, 'outputs': 'ans', 'trainingSamples': 60,
                        'validationSamples': 20, 'workingDir': 'SurrogateTraining'},
  # tensor_poly is prod(1 + x_i): with x_i uniform on [-1, 1], a total-degree-3 expansion is exact
  # (mean 1, variance (4/3)**3 - 1 = 1.370370...), so the score must be perfect
  'surrogateFromData': {'data': 'data/runs.csv', 'inputs': 'x1, x2', 'outputs': 'y, z', 'folds': 5,
                        'workingDir': 'SurrogateFromData'},
  'sparseGridCollocation': {'model': '../../AnalyticModels/tensor_poly.py',
                            'variables': [{'name': f'x{i}', 'distribution': 'Uniform',
                                           'params': {'lowerBound': -1, 'upperBound': 1}} for i in (1, 2, 3)],
                            'outputs': 'ans', 'order': 3, 'validationSamples': 20,
                            'workingDir': 'SparseGridCollocation'},
  'optimization': {'model': '../../AnalyticModels/optimizing/beale.py',
                   'variables': [{'name': 'x', 'lower': -4.5, 'upper': 4.5, 'initial': 1.0},
                                 {'name': 'y', 'lower': -4.5, 'upper': 4.5, 'initial': 1.0}],
                   'outputs': 'ans', 'objective': 'ans', 'limit': 1000, 'workingDir': 'Optimization'},
  'geneticAlgorithm': {'model': '../../AnalyticModels/optimizing/beale.py',
                       'variables': [{'name': 'x', 'lower': -4.5, 'upper': 4.5}, {'name': 'y', 'lower': -4.5, 'upper': 4.5}],
                       'outputs': 'ans', 'objectives': 'ans', 'populationSize': 20, 'generations': 15,
                       'workingDir': 'GeneticAlgorithm'},
  'bayesianOptimization': {'model': '../../AnalyticModels/optimizing/matyas.py',
                           'variables': [{'name': 'x', 'lower': -10, 'upper': 10},
                                         {'name': 'y', 'lower': -10, 'upper': 10}],
                           'outputs': 'ans', 'objective': 'ans', 'initialSamples': 10, 'limit': 20,
                           'workingDir': 'BayesianOptimization'},
  'clustering': {'data': 'data/blobs.csv', 'features': 'x1, x2', 'clusters': 3, 'workingDir': 'Clustering'},
}

# further decks of a workflow already in ANSWERS: deck name -> (workflow id, answers)
EXTRA = {
  'geneticAlgorithmPareto': ('geneticAlgorithm',
                             {'model': '../../AnalyticModels/optimizing/ZDT_model.py',
                              'variables': [{'name': f'x{i}', 'lower': 0, 'upper': 1} for i in (1, 2, 3)],
                              'outputs': 'obj1, obj2', 'objectives': 'obj1, obj2', 'goals': 'min',
                              'populationSize': 20, 'generations': 80, 'workingDir': 'GeneticAlgorithmPareto'}),
  'uncertaintyPropagationHistory': ('uncertaintyPropagation',
                                    {'model': 'decay.py', 'outputs': 'y', 'pivot': 'time', 'samples': 200,
                                     'variables': [{'name': 'a', 'distribution': 'Uniform', 'params': {'lowerBound': 1, 'upperBound': 2}},
                                                   {'name': 'k', 'distribution': 'Uniform', 'params': {'lowerBound': 0.1, 'upperBound': 0.5}}],
                                     'workingDir': 'UncertaintyPropagationHistory'}),
  'sensitivityHistory': ('sensitivity',
                         {'model': 'decay.py', 'outputs': 'y', 'pivot': 'time', 'samples': 200,
                          'variables': [{'name': 'a', 'distribution': 'Uniform', 'params': {'lowerBound': 1, 'upperBound': 2}},
                                        {'name': 'k', 'distribution': 'Uniform', 'params': {'lowerBound': 0.1, 'upperBound': 0.5}}],
                          'workingDir': 'SensitivityHistory'}),
  'clusteringMixture': ('clustering', {'data': 'data/blobs.csv', 'features': 'x1, x2', 'method': 'GaussianMixture',
                                       'clusters': 3, 'workingDir': 'ClusteringMixture'}),
}

if __name__ == '__main__':
  assert sorted(ANSWERS) == sorted(Workflows.WORKFLOWS), 'every workflow template needs a test deck'
  decks = {wid: (wid, answers) for wid, answers in ANSWERS.items()}
  decks.update(EXTRA)
  for name, (wid, answers) in decks.items():
    with open(os.path.join(HERE, f'{name}.xml'), 'w', encoding='utf-8') as out:
      out.write(Workflows.buildXML(wid, answers))
    print(f'wrote {name}.xml')

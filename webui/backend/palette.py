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
How the palette groups RAVEN's types, the way the user manual does, and which registered names it
leaves out because nobody writes them in an input.

Groups come from where RAVEN keeps the code, so a new type lands in the right group by itself:
  - ROMs: the manual's families (internal, scikit-learn, TensorFlow-Keras); scikit-learn ROMs by
    their sub-package (ScikitLearn/LinearModel -> "Linear models"), the DMD family by its package,
    the other internal ROMs by method.
  - PostProcessors: the manual's chapter order (postprocessor.tex), clustered by purpose.
  - Types an installed plugin registers: a group named after the plugin (its package).
Left out (never written as a subType):
  - a base class another registered type derives from, or a second name for the same class, unless
    the manual documents it (HybridModelBase, ValidationBase, KerasBase...);
  - ROM collections, which RAVEN builds itself from a ROM's <Segment> (Models/ROM.py,
    segmentNameToClass).

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / 'doc' / 'user_manual'

# order of the Models chapter (model.tex)
MODEL_ORDER = ['Code', 'Dummy', 'ROM', 'ExternalModel', 'EnsembleModel', 'HybridModel', 'LogicalModel', 'PostProcessor']
_SKLEARN = {'LinearModel': 'Linear models', 'NaiveBayes': 'Naive Bayes', 'NeuralNetwork': 'Neural networks (MLP)',
            'GaussianProcess': 'Gaussian processes', 'MultiClass': 'Multiclass', 'Neighbors': 'Nearest neighbors',
            'SVM': 'Support vector machines', 'Tree': 'Decision trees', 'Ensemble': 'Ensembles',
            'DiscriminantAnalysis': 'Discriminant analysis'}
_INTERNAL = {'NDspline': 'Interpolation', 'NDinvDistWeight': 'Interpolation', 'GaussPolynomialRom': 'Polynomial expansions',
             'HDMRRom': 'Polynomial expansions', 'PolyExponential': 'Polynomial expansions', 'MSR': 'Topology',
             'ARMA': 'Time series', 'SyntheticHistory': 'Time series', 'MultiResolutionTSA': 'Time series',
             'pickledROM': 'Saved models'}
# postprocessor.tex lists these in this order; consecutive ones share a purpose
_PP = [('Statistics', ['BasicStatistics', 'SubdomainBasicStatistics', 'ComparisonStatistics', 'ImportanceRank', 'EconomicRatio']),
       ('Reliability and limit surfaces', ['SafestPoint', 'LimitSurface', 'LimitSurfaceIntegral']),
       ('Data mining and topology', ['TopologicalDecomposition', 'DataMining', 'ParetoFrontier', 'SparseSensing']),
       ('Metrics and validation', ['Metric', 'CrossValidation', 'Probabilistic', 'PPDSS', 'PhysicsGuidedCoverageMapping']),
       ('Time series and signals', ['ValueDuration', 'FastFourierTransform', 'TSACharacterizer']),
       ('History sets', ['HistorySetDelay', 'HStoPSOperator', 'HistorySetSampling', 'HistorySetSync', 'HistorySetSnapShot',
                         'HS2PS', 'TypicalHistoryFromHistorySet', 'RealizationAverager']),
       ('Data selection', ['SampleSelector', 'dataObjectLabelFilter']),
       ('Custom (Python)', ['External'])]
_PP_GROUP = {name: group for group, names in _PP for name in names}
_ROM_BUILT_INTERNALLY = 'ravenframework.SupervisedLearning.ROMCollection'


def documentedNames():
  """
    Every name the user manual gives a section to (spaces dropped: "External Model" -> ExternalModel).
    @ In, None
    @ Out, names, set, documented names
  """
  names = set()
  for tex in MANUAL.rglob('*.tex'):
    try:
      text = tex.read_text(errors='ignore')
    except OSError:
      continue
    for title in re.findall(r'\\(?:sub)*section\*?\{([^}]*)\}', text):
      names.add(title.replace(' ', ''))
  return names


def _plugin(module):
  """
    @ In, module, str, module of a class
    @ Out, plugin, str or None, the plugin package when the class does not come from RAVEN
  """
  return None if module.startswith('ravenframework') else module.split('.')[0]


def _hidden(classes, documented, parentsToo=False):
  """
    @ In, classes, dict, name -> class
    @ In, documented, set, names the manual documents
    @ In, parentsToo, bool, optional, also leave out undocumented parent classes (ROMs, where every
      subType is one concrete algorithm; elsewhere a parent such as DataSet or GenericCode is real)
    @ Out, hidden, set, names to leave out of the palette
  """
  hidden = set()
  for name, cls in classes.items():
    if getattr(cls, '__module__', '') == _ROM_BUILT_INTERNALLY:
      hidden.add(name)                      # built by RAVEN from a ROM's <Segment>
    elif name in documented:
      continue
    elif re.search(r'(Base|Interface)$', name):
      hidden.add(name)                      # RAVEN names its abstract classes ...Base / ...Interface
    elif parentsToo and any(o is not cls and isinstance(o, type) and issubclass(o, cls) for o in classes.values()):
      hidden.add(name)
  # two names for one class: keep the documented one (else the first alphabetically)
  byClass = {}
  for name, cls in classes.items():
    byClass.setdefault(cls, []).append(name)
  for names in byClass.values():
    if len(names) > 1:
      keep = next((n for n in sorted(names) if n in documented), sorted(names)[0])
      hidden.update(n for n in names if n != keep)
  return hidden


def groupOf(block, entity, name, cls):
  """
    Palette folder path of one subType.
    @ In, block, str, e.g. Models
    @ In, entity, str, e.g. ROM
    @ In, name, str, the subType
    @ In, cls, type, its class
    @ Out, path, list, folders under the entity type (empty: directly under it)
  """
  module = getattr(cls, '__module__', '')
  plugin = _plugin(module)
  if plugin:
    return ['Plugins', plugin]
  parts = module.split('.')
  if (block, entity) == ('Models', 'ROM'):
    if 'ScikitLearn' in parts:
      sub = parts[parts.index('ScikitLearn') + 1] if len(parts) > parts.index('ScikitLearn') + 2 else ''
      return ['scikit-learn', _SKLEARN.get(sub, 'Other')]
    if 'DMD' in parts:
      return ['Internal', 'Dynamic mode decomposition']
    if name.startswith('Keras'):
      return ['TensorFlow-Keras']
    return ['Internal', _INTERNAL.get(parts[-1], _INTERNAL.get(name, 'Other'))]
  if (block, entity) == ('Models', 'PostProcessor'):
    return [_PP_GROUP.get(name, 'Other')]
  return []


def organize(block, entity, classes, documented):
  """
    @ In, block, str, block name
    @ In, entity, str, entity type whose subTypes these are
    @ In, classes, dict, subType -> class
    @ In, documented, set, names the manual documents
    @ Out, (groups, hidden), (dict, set), subType -> folder path, and the names left out
  """
  hidden = _hidden(classes, documented, parentsToo=(block, entity) == ('Models', 'ROM'))
  return {n: groupOf(block, entity, n, c) for n, c in classes.items() if n not in hidden}, hidden


def hiddenEntities(classes, documented):
  """
    @ In, classes, dict, entity type -> class (one block)
    @ In, documented, set, names the manual documents
    @ Out, hidden, set, entity types to leave out (e.g. HybridModelBase)
  """
  return _hidden(classes, documented)


# folder order in the palette: the manual's families first, then methods, then the catch-alls
FOLDER_ORDER = (['Internal', 'scikit-learn', 'TensorFlow-Keras']
                + ['Interpolation', 'Polynomial expansions', 'Dynamic mode decomposition', 'Time series', 'Topology', 'Saved models']
                + list(_SKLEARN.values()) + [g for g, _ in _PP] + ['Other', 'Plugins'])

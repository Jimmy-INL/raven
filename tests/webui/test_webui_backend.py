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
  Tests for the RAVEN GUI backend: the schema is built from RAVEN's InputData specs, and the
  validator accepts what RAVEN accepts and reports what RAVEN rejects.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# RAVEN probes DISPLAY with a Tk window at import (utils.displayAvailable); the backend draws
# nothing, and an unreachable display makes that probe block, so run headless.
os.environ.pop('DISPLAY', None)

fastapi = pytest.importorskip('fastapi')
from fastapi.testclient import TestClient

from webui.backend.app import app
from webui.backend.validate import validateDeck

client = TestClient(app)
GOOD = ROOT / 'tests' / 'framework' / 'Samplers' / 'NoVars' / 'mc.xml'


def testBlocksListEveryFactoryType():
  blocks = client.get('/api/schema/blocks').json()
  assert {'Samplers', 'Models', 'Steps', 'DataObjects', 'Distributions', 'OutStreams'} <= set(blocks)
  assert {'MonteCarlo', 'Grid', 'LimitSurfaceSearch'} <= set(blocks['Samplers']['entities'])
  assert 'ARMA' in blocks['Models']['subTyped']['ROM']
  assert len(blocks['Models']['subTyped']['ROM']) > 50


def testEntityDescribesAttributesAndChildren():
  mc = client.get('/api/schema/entity/Samplers/MonteCarlo').json()
  assert any(a['name'] == 'name' and a['required'] for a in mc['attributes'])
  children = {c['name'] for c in mc['children']}
  assert {'samplerInit', 'variable'} <= children


def testSubTypeMerge():
  rom = client.get('/api/schema/entity/Models/ROM', params={'subType': 'ARMA'}).json()
  children = {c['name'] for c in rom['children']}
  assert 'P' in children and 'Q' in children


def testMissingSubTypeUsesRavensDefault():
  # RAVEN reads a <Plot> without subType as a GeneralPlot (PlotEntity.defaultInterface)
  plot = client.get('/api/schema/entity/OutStreams/Plot').json()
  attrs = {a['name']: a for a in plot['attributes']}
  assert 'overwrite' in attrs
  assert attrs['subType']['default'] == 'GeneralPlot'
  assert plot == client.get('/api/schema/entity/OutStreams/Plot', params={'subType': 'GeneralPlot'}).json()
  # a ROM has no default: without subType it stays the bare ROM spec
  rom = client.get('/api/schema/entity/Models/ROM').json()
  assert 'P' not in {c['name'] for c in rom['children']}


def testUnknownEntity404():
  assert client.get('/api/schema/entity/Samplers/Nope').status_code == 404


def testValidDeckAccepted():
  result = client.post('/api/deck/validate', json={'xml': GOOD.read_text(), 'workingDir': str(GOOD.parent)}).json()
  assert result['ok'], result['errors']
  assert result['entities'] > 0


def testBadAttributeRejectedWithPath():
  text = GOOD.read_text().replace('<MonteCarlo name=', '<MonteCarlo bogus="1" name=', 1)
  result = validateDeck(text, str(GOOD.parent))
  assert not result['ok']
  assert any('Samplers.MonteCarlo' in e['path'] and 'bogus' in e['message'] for e in result['errors'])


def testUnknownEntityTypeRejected():
  text = GOOD.read_text().replace('<MonteCarlo', '<MonteCarloo', 1).replace('</MonteCarlo>', '</MonteCarloo>', 1)
  result = validateDeck(text, str(GOOD.parent))
  assert any('unknown Samplers type' in e['message'] for e in result['errors'])


def testMalformedXMLReportsLine():
  result = validateDeck('<Simulation>\n<Steps>\n</Simulation>')
  assert not result['ok'] and result['errors'][0]['line'] == 3


def testWrongValueTypeRejected():
  text = GOOD.read_text().replace('<limit>', '<limit>abc', 1)
  result = validateDeck(text, str(GOOD.parent))
  assert not result['ok']


def testRunStreamsLogAndFinishes(monkeypatch, tmp_path):
  import time
  monkeypatch.setenv('RAVEN_STUDIO_LAUNCHER', str(ROOT / 'tests' / 'webui' / 'fake_raven.sh'))
  monkeypatch.setenv('FAKE_RAVEN_STEP_SECONDS', '0')
  from webui.backend import runs
  monkeypatch.setattr(runs, 'RUNS', tmp_path)
  deck = '<Simulation><RunInfo><Sequence>a,b</Sequence></RunInfo></Simulation>'
  run = client.post('/api/runs', json={'xml': deck, 'name': 't.xml'}).json()
  for _ in range(100):
    status = client.get(f"/api/runs/{run['id']}").json()
    if status['run']['status'] not in ('queued', 'running'):
      break
    time.sleep(0.05)
  assert status['run']['status'] == 'done', status
  assert 'Beginning MultiRun step "a"' in status['log']['text'] and 'step "b"' in status['log']['text']
  # offset polling returns only new text
  again = client.get(f"/api/runs/{run['id']}", params={'offset': status['log']['offset']}).json()
  assert again['log']['text'] == ''


def testExamplesListAndLoad():
  examples = client.get('/api/examples').json()
  assert any(e['id'].endswith('forwardSamplingMontecarlo.xml') for e in examples)
  deck = client.get('/api/examples/' + examples[0]['id']).json()
  assert deck['xml'].lstrip().startswith('<') and Path(deck['dir']).is_dir()
  # traversal out of the user guide is refused (encoded so the client does not normalize it away)
  assert client.get('/api/examples/..%2F..%2F..%2Fsetup.py').status_code == 404
  from webui.backend.examples import load
  assert load('../../../setup.py') is None


def testDocsAreMarkdownNotLatex():
  rom = client.get('/api/schema/entity/Models/ROM', params={'subType': 'ARMA'}).json()
  assert '\\begin{' not in rom['description'] and '\\xmlNode' not in rom['description']
  assert rom['summary']


def testIgnoreVersionsReachesRaven(monkeypatch, tmp_path):
  # the opt-in sets RAVEN's own switch for the run; without it the variable is not set
  import time
  probe = tmp_path / 'probe.sh'
  probe.write_text('#!/bin/bash\necho "RAVEN_IGNORE_VERSIONS=${RAVEN_IGNORE_VERSIONS:-unset}"\n')
  probe.chmod(0o755)
  monkeypatch.setenv('RAVEN_STUDIO_LAUNCHER', str(probe))
  monkeypatch.delenv('RAVEN_IGNORE_VERSIONS', raising=False)
  from webui.backend import runs
  monkeypatch.setattr(runs, 'RUNS', tmp_path)
  out = {}
  for flag in (False, True):
    run = client.post('/api/runs', json={'xml': '<Simulation/>', 'ignoreVersions': flag}).json()
    for _ in range(100):
      status = client.get(f"/api/runs/{run['id']}").json()
      if status['run']['status'] not in ('queued', 'running'):
        break
      time.sleep(0.05)
    out[flag] = status
  assert 'RAVEN_IGNORE_VERSIONS=unset' in out[False]['log']['text']
  assert 'RAVEN_IGNORE_VERSIONS=1' in out[True]['log']['text'] and out[True]['run']['ignoreVersions']


def testOpenedDeckIsLocatedByContent():
  # a deck opened from a file arrives without its folder; one with relative paths is found by
  # name + identical content, so it runs from where its ModuleToLoad resolves
  deck = ROOT / 'tests' / 'framework' / 'Optimizers' / 'GeneticAlgorithms' / 'continuous' / 'constrained' / 'testGATownsendConstrainedInvLin.xml'
  r = client.post('/api/decks/locate', json={'name': deck.name, 'xml': deck.read_text()}).json()
  assert r['needsFolder'] and r['folders'] == [str(deck.parent)]
  # an edited copy is not "identical": no folder is guessed
  r = client.post('/api/decks/locate', json={'name': deck.name, 'xml': deck.read_text() + '\n<!-- edited -->'}).json()
  assert r['needsFolder'] and r['folders'] == []
  # a self-contained deck needs no folder
  r = client.post('/api/decks/locate', json={'name': 'x.xml', 'xml': '<Simulation><RunInfo><WorkingDir>w</WorkingDir></RunInfo></Simulation>'}).json()
  assert not r['needsFolder']


def testEnvironmentCheckUsesRavensOwnTools():
  # the GUI's pre-run check must agree with what raven_framework does: it activates the env with
  # establish_conda_env.sh and runs library_handler.checkLibraries in it, from a clean shell
  r = client.get('/api/env').json()
  assert r['state'] in ('ok', 'outdated', 'missing', 'error')
  if r['state'] != 'error':
    assert r['env'] and r['python'] and r['pythonVersion']
    assert r['ok'] == (not r['missing'] and not r['wrong'])
    for w in r['wrong']:
      assert {'lib', 'need', 'found'} <= set(w)
  assert client.get('/api/env').json()['checkedAt'] == r['checkedAt']     # cached
  assert client.get('/api/env', params={'refresh': True}).json()['checkedAt'] >= r['checkedAt']


def _plotRun(folder, plots):
  """
    A tiny run folder: a deck with the given <Plot> entities and one PNG per plot.
    @ In, folder, Path, where to make it
    @ In, plots, list, (name, subType, {setting: value})
    @ Out, folder, Path, the run folder
  """
  from PIL import Image
  folder.mkdir(parents=True, exist_ok=True)
  body = ''.join(f'<Plot name="{n}" subType="{s}">' + ''.join(f'<{k}>{v}</{k}>' for k, v in opts.items()) + '</Plot>'
                 for n, s, opts in plots)
  (folder / 'deck.xml').write_text(f'<Simulation><OutStreams>{body}</OutStreams></Simulation>')
  for n, _, _ in plots:
    Image.new('RGB', (8, 8), 'white').save(folder / f'1-{n}.png')
  return folder


def testPluginDashboardHooks(tmp_path):
  # a plugin's studio.py adds its own dashboard slots and labels; without it, its figures are
  # generic, and a hook that raises is skipped instead of breaking the scan
  from webui.backend import runscan
  plugin = tmp_path / 'SomePlugin'
  (plugin / 'src').mkdir(parents=True)
  (plugin / 'src' / 'studio.py').write_text(
    "STUDIO_API = 1\n"
    "def dashboardCategories():\n  return [{'key': 'maps', 'name': 'Maps', 'hue': 'amber'}]\n"
    "def classifyPlot(name, kind, settings, animated):\n"
    "  return {'cat': 'maps', 'label': settings.get('title', 'Map'), 'note': '2D'} if kind == 'MapPlot' else None\n"
    "def classifyFile(name, animated):\n  raise RuntimeError('broken hook')\n")
  run = _plotRun(tmp_path / 'run', [('m', 'SomePlugin.MapPlot', {'title': 'Power map'}), ('p', 'SamplePlot', {})])
  try:
    runscan.configure(ROOT, [plugin])
    r = runscan.scan(run)
    assert [c['key'] for c in r['categories']] == ['maps', 'samples']
    assert r['categories'][0]['hue'] == 'amber'
    m = next(f for f in r['figures'] if f['plot'] == 'm')
    assert (m['cat'], m['label'], m['note'], m['family']) == ('maps', 'Power map', '2D', 'SomePlugin')
    (run / 'loose_figure.png').write_bytes((run / '1-m.png').read_bytes())
    assert any(f['plot'] == 'loose_figure' for f in runscan.scan(run)['figures'])   # failing hook skipped
    runscan.configure(ROOT, [])
    r = runscan.scan(run)
    assert [c['key'] for c in r['categories']] == ['samples', 'other']
    assert next(f for f in r['figures'] if f['plot'] == 'm')['cat'] == 'other'
  finally:
    runscan.configure(ROOT, [Path(p) for p in __import__('webui.backend.examples', fromlist=['x']).pluginRoots()])


def testPluginWithoutMatchingApiIsIgnored(tmp_path):
  from webui.backend import pluginhooks
  for i, body in enumerate(('STUDIO_API = 99\n', 'raise ImportError("x")\n', '')):
    p = tmp_path / f'P{i}'
    p.mkdir()
    (p / 'studio.py').write_text(body)
  assert pluginhooks.load([tmp_path / f'P{i}' for i in range(3)] + [tmp_path / 'missing']) == []


def testExploreRouteUsesPluginExplorers(tmp_path):
  # /api/explore hands a file to the installed plugins; a deck no plugin claims gets None
  from webui.backend import runscan
  plugin = tmp_path / 'MapPlugin'
  plugin.mkdir()
  (plugin / 'studio.py').write_text(
    "STUDIO_API = 1\n"
    "def exploreInput(name, text):\n"
    "  if not text.startswith('<map>'):\n    return None\n"
    "  return {'title': 'Map', 'subtitle': '', 'summary': [], 'issues': [], 'spans': {'a': [[1, 5, 6]]},\n"
    "          'views': [{'id': 'v', 'kind': 'grid', 'title': 'Map', 'rows': 1, 'cols': 1, 'colLabels': [None], 'rowLabels': [None],\n"
    "                     'layers': [{'id': 'l', 'title': 'L', 'legend': [], 'cells': [{'id': 'a', 'r': 0, 'c': 0, 'key': 'x'}]}]}]}\n")
  try:
    runscan.configure(ROOT, [plugin])
    r = client.post('/api/explore', json={'name': 'm.xml', 'text': '<map>1</map>'}).json()['explorer']
    assert r['plugin'] == 'MapPlugin' and r['spans'] == {'a': [[1, 5, 6]]}
    assert client.post('/api/explore', json={'name': 'mc.xml', 'text': GOOD.read_text()}).json() == {'explorer': None}
    runscan.configure(ROOT, [])
    assert client.post('/api/explore', json={'name': 'm.xml', 'text': '<map>1</map>'}).json() == {'explorer': None}
  finally:
    runscan.configure(ROOT, [Path(p) for p in __import__('webui.backend.examples', fromlist=['x']).pluginRoots()])


def testInterfaceCheckReachesRaven(monkeypatch, tmp_path):
  # the option adds RAVEN's own command-line flag (Driver.py reads "interfaceCheck"); off by default
  import time
  probe = tmp_path / 'probe.sh'
  probe.write_text('#!/bin/bash\necho "ARGS: ${*:2}"\n')
  probe.chmod(0o755)
  monkeypatch.setenv('RAVEN_STUDIO_LAUNCHER', str(probe))
  from webui.backend import runs
  monkeypatch.setattr(runs, 'RUNS', tmp_path)
  out = {}
  for flag in (False, True):
    run = client.post('/api/runs', json={'xml': '<Simulation/>', 'interfaceCheck': flag}).json()
    for _ in range(100):
      status = client.get(f"/api/runs/{run['id']}").json()
      if status['run']['status'] not in ('queued', 'running'):
        break
      time.sleep(0.05)
    out[flag] = status
  assert 'interfaceCheck' not in out[False]['log']['text'] and not out[False]['run']['interfaceCheck']
  assert 'ARGS: interfaceCheck' in out[True]['log']['text'] and out[True]['run']['interfaceCheck']


def testDeckSectionsHaveFullSpecs():
  # RunInfo, TestInfo and VariableGroups are not described by RAVEN's InputData specs; Studio
  # builds them from what RAVEN reads, so the palette and inspector can offer every setting
  blocks = client.get('/api/schema/blocks').json()
  assert {b for b, v in blocks.items() if v['settings']} == {'RunInfo', 'TestInfo', 'VariableGroups'}
  runInfo = client.get('/api/schema/block/RunInfo').json()
  names = [c['name'] for c in runInfo['children']]
  source = (ROOT / 'ravenframework' / 'Simulation.py').read_text()
  body = source[source.find('def __readRunInfo'):]
  body = body[:body.find('\n  def ', 1)]
  import re
  assert set(names) == set(re.findall(r"element\.tag\s*==\s*'(\w+)'", body))       # every tag RAVEN reads
  assert names[:3] == ['WorkingDir', 'Sequence', 'batchSize']
  byName = {c['name']: c for c in runInfo['children']}
  assert byName['WorkingDir']['minOccurs'] == 1 and byName['batchSize']['contentType']['type'] == 'IntegerType'
  assert 'directory' in byName['WorkingDir']['description']                         # from the user manual
  group = client.get('/api/schema/block/VariableGroups').json()['children'][0]
  assert group['name'] == 'Group' and group['attributes'][0]['name'] == 'name' and group['attributes'][0]['required']
  assert 'classesTested' in [c['name'] for c in client.get('/api/schema/block/TestInfo').json()['children']]


def testPaletteGroupsFollowTheManual():
  # Models in the manual's order; ROMs and PostProcessors in folders; internals left out
  models = client.get('/api/schema/blocks').json()['Models']
  assert models['entities'] == ['Code', 'Dummy', 'ROM', 'ExternalModel', 'EnsembleModel', 'HybridModel', 'LogicalModel', 'PostProcessor']
  rom = models['subGroups']['ROM']
  assert rom['Lasso'] == ['scikit-learn', 'Linear models'] and rom['GaussianProcessRegressor'] == ['scikit-learn', 'Gaussian processes']
  assert rom['HODMD'] == ['Internal', 'Dynamic mode decomposition'] and rom['NDspline'] == ['Internal', 'Interpolation']
  assert rom['KerasMLPRegression'] == ['TensorFlow-Keras']
  # built by RAVEN from <Segment>, or abstract: never offered
  for internal in ('Segments', 'Clusters', 'Collection', 'KerasBase', 'ScikitLearnBase', 'NDinterpolatorRom'):
    assert internal not in models['subTyped']['ROM']
  assert 'DMDBase' in models['subTyped']['ROM']                          # documented in the manual: kept
  pp = models['subGroups']['PostProcessor']
  assert pp['BasicStatistics'] == ['Statistics'] and pp['HistorySetSync'] == ['History sets']
  assert 'ValidationBase' not in models['subTyped']['PostProcessor'] and 'ExternalPostProcessor' not in models['subTyped']['PostProcessor']
  # real types that other types derive from stay
  blocks = client.get('/api/schema/blocks').json()
  assert 'DataSet' in blocks['DataObjects']['entities'] and 'GenericCode' in models['subTyped']['Code']


def testWorkflowCatalogAndBuild(tmp_path):
  """
    The workflow gallery: every template comes with its form, the model scan reads a module's inputs
    and outputs from its source, and a built deck is valid RAVEN input (checked by the same validator).
  """
  workflows = client.get('/api/workflows').json()
  ids = [w['id'] for w in workflows]
  assert ids[0] == 'uncertaintyPropagation' and 'optimization' in ids
  assert all(w['fields'] and w['title'] and w['category'] for w in workflows)
  # a model next to the deck: inputs are read from raven, outputs assigned to it
  (tmp_path / 'model.py').write_text('def run(raven, inputs):\n  raven.y = raven.a * 2 + raven.b\n')
  (tmp_path / 'helper.py').write_text('def notAModel():\n  pass\n')
  models = client.get('/api/workflows/models', params={'dir': str(tmp_path)}).json()
  assert models == [{'file': 'model.py', 'inputs': ['a', 'b'], 'outputs': ['y']}]
  answers = {'model': 'model.py', 'outputs': ['y'], 'samples': 10,
             'variables': [{'name': n, 'distribution': 'Uniform', 'params': {'lowerBound': 0, 'upperBound': 1}}
                           for n in ('a', 'b')]}
  built = client.post('/api/workflows/uncertaintyPropagation', json={'answers': answers, 'dir': str(tmp_path)}).json()
  assert built['validation']['ok'], built['validation']['errors']
  assert built['warnings'] == [] and built['dir'] == str(tmp_path) and built['name'] == 'uncertaintyPropagation.xml'
  assert 'ModuleToLoad="../model"' in built['xml']
  # a missing model is a warning, a wrong answer a 422 naming the field, an unknown workflow a 404
  built = client.post('/api/workflows/uncertaintyPropagation',
                      json={'answers': dict(answers, model='other.py'), 'dir': str(tmp_path)}).json()
  assert built['warnings'] and 'other.py' in built['warnings'][0]
  wrong = client.post('/api/workflows/uncertaintyPropagation', json={'answers': dict(answers, samples=1)})
  assert wrong.status_code == 422 and wrong.json()['detail']['field'] == 'samples'
  assert client.post('/api/workflows/nope', json={'answers': {}}).status_code == 404


def testWorkflowDataListsCsvColumns(tmp_path):
  (tmp_path / 'runs.csv').write_text('x1, x2,y\n1,2,3\n')
  (tmp_path / 'sub').mkdir()
  (tmp_path / 'sub' / 'more.csv').write_text('a,b\n')
  (tmp_path / 'empty.csv').write_text('')
  found = client.get('/api/workflows/data', params={'dir': str(tmp_path)}).json()
  assert found == [{'file': 'runs.csv', 'columns': ['x1', 'x2', 'y']}, {'file': 'sub/more.csv', 'columns': ['a', 'b']}]
  assert client.get('/api/workflows/data').json() == []


def testWorkflowBuildWarnsOfMissingData(tmp_path):
  answers = {'data': 'runs.csv', 'inputs': 'x1', 'outputs': 'y'}
  built = client.post('/api/workflows/surrogateFromData', json={'answers': answers, 'dir': str(tmp_path)}).json()
  assert any('runs.csv' in w for w in built['warnings'])
  (tmp_path / 'runs.csv').write_text('x1,y\n1,2\n')
  built = client.post('/api/workflows/surrogateFromData', json={'answers': answers, 'dir': str(tmp_path)}).json()
  assert built['warnings'] == []
  wrong = client.post('/api/workflows/surrogateFromData', json={'answers': dict(answers, outputs='x1'), 'dir': None})
  assert wrong.status_code == 422 and wrong.json()['detail']['field'] == 'outputs'


def testMetricSubTypeMerge():
  # a Metric is chosen by its subType (SKL, DTW, ...), like a ROM
  skl = client.get('/api/schema/entity/Metrics/Metric', params={'subType': 'SKL'}).json()
  assert 'metricType' in {c['name'] for c in skl['children']}


def testValidateChecksPythonModels(tmp_path):
  # the specs cannot see what a Python model sets; Validate reads its source
  (tmp_path / 'model.py').write_text('import numpy as np\ndef run(raven, inputs):\n'
                                     '  raven.t = np.arange(3.)\n  raven.y = raven.a * raven.t\n')
  deck = ('<Simulation><RunInfo><WorkingDir>out</WorkingDir><Sequence>s</Sequence></RunInfo>'
          '<Models><ExternalModel name="m" subType="" ModuleToLoad="../{module}"><inputs>a</inputs>'
          '<outputs>{outputs}</outputs></ExternalModel></Models>'
          '<Steps><MultiRun name="s"><Input class="DataObjects" type="PointSet">p</Input>'
          '<Model class="Models" type="ExternalModel">m</Model>'
          '<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>'
          '<Output class="DataObjects" type="HistorySet">h</Output></MultiRun></Steps>'
          '<DataObjects><PointSet name="p"><Input>a</Input></PointSet><HistorySet name="h"><Input>a</Input>'
          '<Output>y</Output><options><pivotParameter>{pivot}</pivotParameter></options></HistorySet></DataObjects>'
          '</Simulation>')
  def errors(**kw):
    xml = deck.format(**{'module': 'model', 'outputs': 'y, t', 'pivot': 't', **kw})
    result = client.post('/api/deck/validate', json={'xml': xml, 'workingDir': str(tmp_path)}).json()
    return [e for e in result['errors'] if 'model.py' in e['message'] or 'ModuleToLoad' in e['message']]
  assert errors() == []
  assert 'never sets z' in errors(outputs='y, t, z')[0]['message']
  assert any('time variable "time"' in e['message'] for e in errors(pivot='time'))
  assert 'is not a file' in errors(module='nope')[0]['message']
  # when run() hands the container to a helper, the scan cannot see what it sets: no false alarm
  (tmp_path / 'model.py').write_text('def fill(r):\n  r.t = [0.]\n  r.z = [1.]\ndef run(raven, inputs):\n  fill(raven)\n')
  assert errors(outputs='z, t') == []


def testWorkflowRejectsTimeVariableTheModelDoesNotSet(tmp_path):
  (tmp_path / 'model.py').write_text('def run(raven, inputs):\n  raven.t = [0., 1.]\n  raven.y = [raven.a, raven.a]\n')
  answers = {'model': 'model.py', 'outputs': 'y', 'pivot': 'time', 'samples': 4,
             'variables': [{'name': 'a', 'distribution': 'Uniform', 'params': {'lowerBound': 0, 'upperBound': 1}}]}
  wrong = client.post('/api/workflows/uncertaintyPropagation', json={'answers': answers, 'dir': str(tmp_path)})
  assert wrong.status_code == 422 and wrong.json()['detail']['field'] == 'pivot'
  assert 'it sets t, y' in wrong.json()['detail']['message']
  built = client.post('/api/workflows/uncertaintyPropagation', json={'answers': dict(answers, pivot='t'), 'dir': str(tmp_path)}).json()
  assert built['validation']['ok'], built['validation']['errors']


def testModelScanFollowsRavenEntryPoints(tmp_path):
  from webui.backend.modelcheck import scanModel
  # names set in initialize, and arrays filled element by element, are outputs
  (tmp_path / 'a.py').write_text('import numpy as np\ndef initialize(self, runInfo, inputs):\n  self.time = np.zeros(3)\n'
                                 'def run(self, Input):\n  for i in range(3):\n    self.time[i] = i\n    self.y = self.x\n')
  info = scanModel(tmp_path / 'a.py')
  assert info == {'inputs': ['x'], 'outputs': ['time', 'y'], 'complete': True}
  # createNewInput returns variables the scan cannot list
  (tmp_path / 'b.py').write_text('def createNewInput(self, inputs, samplerType, **kw):\n  return kw["SampledVars"]\n'
                                 'def run(self, Input):\n  self.y = 1.\n')
  assert scanModel(tmp_path / 'b.py')['complete'] is False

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
  Tests for the real-deck snippets (webui/backend/snippets.py): ranking and deduplication on small
  fixture decks, descriptions, references and what a block uses, the cache, the routes, and one sanity
  check on the decks of this checkout.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.pop('DISPLAY', None)   # RAVEN's Tk display probe can block; the backend draws nothing

from webui.backend import companions, snippets


def _deck(sampler, description=None, extra=''):
  """
    @ In, sampler, str, the <Samplers> content
    @ In, description, str, optional, TestInfo description
    @ In, extra, str, optional, more blocks
    @ Out, xml, str, a deck
  """
  info = f'<TestInfo><description>{description}</description></TestInfo>' if description else ''
  return (f'<Simulation>{info}<Distributions><Uniform name="u1"><lowerBound>0</lowerBound><upperBound>1</upperBound></Uniform>'
          f'</Distributions><Samplers>{sampler}</Samplers>{extra}</Simulation>')


def _mc(name='mc', limit=10, extra=''):
  """
    @ In, name, str, optional, sampler name
    @ In, limit, int, optional, samplerInit limit
    @ In, extra, str, optional, more settings
    @ Out, xml, str, a MonteCarlo block
  """
  return (f'<MonteCarlo name="{name}"><samplerInit><limit>{limit}</limit></samplerInit>'
          f'<variable name="x"><distribution>u1</distribution></variable>{extra}</MonteCarlo>')


STEP = """<Steps><MultiRun name="sample">
  <Input class="DataObjects" type="PointSet">placeholder</Input>
  <Model class="Models" type="ExternalModel">model</Model>
  <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
  <Output class="DataObjects" type="PointSet">samples</Output>
</MultiRun></Steps>
<DataObjects><PointSet name="samples"><Input>x</Input><Output>y</Output></PointSet></DataObjects>"""


def _write(path, text):
  """
    @ In, path, Path, file to write (folders created)
    @ In, text, str, content
    @ Out, None
  """
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text, encoding='utf-8')


@pytest.fixture
def decks(tmp_path):
  """
    A guide folder and a test folder of MonteCarlo decks: typical, near-identical, exotic and long ones.
    @ In, tmp_path, Path, pytest temporary folder
    @ Out, sources, list, [(label, folder)]
  """
  guide, tests = tmp_path / 'guide', tmp_path / 'tests'
  rare = '<constant name="c">1</constant><variablesTransformation/><Restart/>'
  _write(guide / 'uq.xml', _deck(_mc(extra=rare), 'This test is an example for the user guide to draw from. '
                                 'It samples a model with Monte Carlo. More text.', STEP))
  _write(tests / 'a_typical.xml', _deck(_mc(), 'Plain Monte Carlo.'))
  _write(tests / 'b_sameShape.xml', _deck(_mc('other', 999), 'Same settings, other values.'))
  _write(tests / 'c_exotic.xml', _deck(_mc(extra=rare)))
  _write(tests / 'd_long.xml', _deck(_mc(extra=''.join(f'<variable name="v{i}"><distribution>u1</distribution></variable>' for i in range(4)) +
                                         '<samplerInit><initialSeed>1</initialSeed></samplerInit>'), 'Long one.'))
  _write(tests / 'e_noInit.xml', _deck('<MonteCarlo name="bare"><variable name="x"><distribution>u1</distribution></variable></MonteCarlo>'))
  _write(tests / 'gold' / 'skipped.xml', _deck(_mc('gold')))
  _write(tests / 'plugins' / 'skipped.xml', _deck(_mc('plugin')))
  return [('guide', guide), ('test', tests)]


@pytest.fixture
def index(decks):
  """
    @ In, decks, list, sources from the decks fixture
    @ Out, index, dict, the snippet index of the fixture decks
  """
  return snippets.buildIndex(decks)


def testRankingAndDedupe(index):
  """ Guide decks first; then typical and short before exotic and long; the same shape is kept once. """
  got = snippets.snippetsFor('Samplers', 'MonteCarlo', index=index)
  names = [Path(s['deck']).name for s in got]
  assert names[0] == 'uq.xml' and got[0]['label'] == 'guide'
  # b_sameShape has a_typical's shape and c_exotic the guide deck's (only values and names differ): each
  # kept once, the better ranked; gold and plugins folders are never mined
  assert names[1:] == ['a_typical.xml', 'd_long.xml', 'e_noInit.xml']
  typical, long, bare = got[1:]
  assert typical['complete'] == 1.0 and typical['rare'] == 0
  assert long['complete'] == 1.0 and long['rare'] == 1      # samplerInit/initialSeed: 1 block in 6
  assert bare['complete'] == 0.5                             # no samplerInit/limit, the common settings
  for s in got:
    assert ET.fromstring(s['xml']).tag == 'MonteCarlo' and s['block'] == 'Samplers'
  assert snippets.counts(index)['Samplers|MonteCarlo|*'] == len(got) == 4


def testRareSettingsRankLower(tmp_path):
  """ With five or more blocks of a kind, a setting fewer than a fifth use ranks a block below longer ones. """
  folder = tmp_path / 'decks'
  for i in range(5):
    _write(folder / f'plain{i}.xml', _deck(_mc(f'm{i}', i)))
  for i in range(2):
    _write(folder / f'const{i}.xml', _deck(_mc(f'c{i}', extra='<constant name="a">1</constant><constant name="b">2</constant>')))
  _write(folder / 'odd.xml', _deck(_mc('odd', extra='<Restart/>')))
  got = snippets.snippetsFor('Samplers', 'MonteCarlo', index=snippets.buildIndex([('test', folder)]))
  assert [(s['name'], s['size'], s['rare']) for s in got] == [('m0', 5, 0), ('c0', 7, 0), ('odd', 6, 1)]


def testLimit(decks):
  """ At most `limit` snippets per kind. """
  idx = snippets.buildIndex(decks, limit=2)
  assert len(snippets.snippetsFor('Samplers', 'MonteCarlo', index=idx)) == 2


def testDescriptionRefsAndUses(index):
  """ First sentence of the description (boilerplate gone), else the file name; references and uses. """
  got = {Path(s['deck']).name: s for s in snippets.snippetsFor('Samplers', 'MonteCarlo', index=index)}
  assert got['uq.xml']['description'] == 'This deck samples a model with Monte Carlo.'
  assert got['a_typical.xml']['description'] == 'Plain Monte Carlo.'
  assert got['e_noInit.xml']['description'] == 'e_noInit.xml'
  assert got['uq.xml']['refs'] == [{'role': 'distribution', 'name': 'u1', 'block': 'Distributions', 'type': 'Uniform', 'subType': None}]
  step = snippets.snippetsFor('Steps', 'MultiRun', index=index, withUses=True)[0]
  roles = {(r['role'], r['name']) for r in step['refs']}
  assert roles == {('Input', 'placeholder'), ('Model', 'model'), ('Sampler', 'mc'), ('Output', 'samples')}
  # what it uses in its own deck, transitively (the sampler's distribution), never a name the deck lacks
  assert [(u['block'], u['name']) for u in step['uses']] == [('Samplers', 'mc'), ('DataObjects', 'samples'), ('Distributions', 'u1')]
  assert all(ET.fromstring(u['xml']).get('name') == u['name'] for u in step['uses'])


def testSubTypeKeys(tmp_path):
  """ A subType card gets its subType's blocks; the type card gets every subType, near-identical ones kept apart. """
  folder = tmp_path / 'decks'
  _write(folder / 'a.xml', '<Simulation><Models><ROM name="r" subType="MSR"><Target>y</Target></ROM></Models></Simulation>')
  _write(folder / 'b.xml', '<Simulation><Models><ROM name="r" subType="SVR"><Target>y</Target></ROM></Models></Simulation>')
  idx = snippets.buildIndex([('test', folder)])
  assert [s['subType'] for s in snippets.snippetsFor('Models', 'ROM', 'MSR', index=idx)] == ['MSR']
  assert sorted(s['subType'] for s in snippets.snippetsFor('Models', 'ROM', index=idx)) == ['MSR', 'SVR']
  assert snippets.counts(idx) == {'Models|ROM|*': 2, 'Models|ROM|MSR': 1, 'Models|ROM|SVR': 1}


def testCache(decks, tmp_path, monkeypatch):
  """ The index is cached beside the companion index, reused while the fingerprint holds, rebuilt after. """
  monkeypatch.setenv('RAVEN_STUDIO_CACHE', str(tmp_path / 'cache'))
  monkeypatch.setattr(companions, 'defaultSources', lambda: decks)
  monkeypatch.setattr(snippets, '_INDEX', {'data': None, 'checked': 0.0})
  first = snippets.getIndex()
  assert snippets.cacheFile() == tmp_path / 'cache' / 'snippets.json' and snippets.cacheFile().is_file()
  monkeypatch.setattr(snippets, '_INDEX', {'data': None, 'checked': 0.0})
  realBuild = snippets.buildIndex
  monkeypatch.setattr(snippets, 'buildIndex', lambda *a, **k: pytest.fail('rebuilt despite a valid cache'))
  assert snippets.getIndex()['fingerprint'] == first['fingerprint']
  monkeypatch.setattr(snippets, 'buildIndex', realBuild)
  monkeypatch.setattr(snippets, '_INDEX', {'data': None, 'checked': 0.0})
  added = decks[1][1] / 'more' / 'f.xml'
  _write(added, _deck(_mc(extra='<Restart/>')))
  later = time.time() + 5
  os.utime(added, (later, later))
  assert snippets.getIndex()['fingerprint'] != first['fingerprint']


def testRoutes(index, monkeypatch):
  """ /api/snippets returns a kind's snippets with their uses; /api/snippets/counts the counts. """
  pytest.importorskip('fastapi')
  from fastapi.testclient import TestClient
  from webui.backend.app import app
  monkeypatch.setattr(snippets, 'getIndex', lambda refresh=False: index)
  client = TestClient(app)
  got = client.get('/api/snippets', params={'block': 'Steps', 'type': 'MultiRun'})
  assert got.status_code == 200
  body = got.json()
  assert len(body) == 1 and set(body[0]) >= {'id', 'xml', 'deck', 'label', 'description', 'refs', 'uses', 'name'}
  assert client.get('/api/snippets', params={'block': 'Samplers', 'type': 'Nope'}).json() == []
  counts = client.get('/api/snippets/counts').json()
  assert counts['Samplers|MonteCarlo|*'] == 4 and counts['Steps|MultiRun|*'] == 1


def testDecksMeantToFailGiveNoSnippets(tmp_path):
  """ Regression: a palette block could come from a deck RAVEN's test spec expects to fail. """
  tests = tmp_path / 'tests'
  _write(tests / 'good.xml', _deck(_mc('good')))
  _write(tests / 'broken.xml', _deck(_mc('broken')))
  _write(tests / 'tests', "[Tests]\n [./good]\n  type = 'RavenFramework'\n  input = 'good.xml'\n [../]\n"
                          " [./broken]\n  type = 'RavenFramework'\n  input = 'broken.xml'\n  expected_fail = true\n [../]\n[]\n")
  idx = snippets.buildIndex([('test', tests)])
  assert idx['stats']['decks'] == 1
  assert [s['name'] for s in snippets.snippetsFor('Samplers', 'MonteCarlo', index=idx)] == ['good']


def testRealDecks():
  """ This checkout: MonteCarlo has 3+ snippets, the first from a user-guide deck, all parse, none from plugins. """
  idx = snippets.buildIndex()
  got = snippets.snippetsFor('Samplers', 'MonteCarlo', index=idx)
  assert len(got) >= 3
  assert got[0]['label'] == 'guide' and got[0]['deck'].startswith('tests/framework/user_guide/')
  for s in got:
    assert ET.fromstring(s['xml']).tag == 'MonteCarlo'
  assert not any(s['deck'].startswith('plugins/') or '/plugins/' in s['deck'] for s in idx['snippets'])
  assert all(len(v) <= snippets.LIMIT for v in idx['byKey'].values())
  assert not any(s['deck'] == 'tests/framework/Samplers/NoVars/stratified.xml' for s in idx['snippets'])   # an expected failure

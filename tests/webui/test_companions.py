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
  Tests for the companion graph (webui/backend/companions.py): mining small fixture decks, the
  suggestions and template matches built from them, the cache, the routes, and one sanity check on the
  decks of this checkout.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.pop('DISPLAY', None)   # RAVEN's Tk display probe can block; the backend draws nothing

from webui.backend import companions

UQ = """<Simulation>
  <RunInfo><Sequence>sample, write</Sequence></RunInfo>
  <Distributions>
    <Uniform name="u1"><lowerBound>0</lowerBound><upperBound>1</upperBound></Uniform>
  </Distributions>
  <Samplers>
    <MonteCarlo name="mc">
      <samplerInit><limit>3</limit></samplerInit>
      <variable name="x"><distribution>u1</distribution></variable>
    </MonteCarlo>
  </Samplers>
  <Models><ExternalModel name="model" subType=""><inputs>x</inputs><outputs>y</outputs></ExternalModel></Models>
  <DataObjects>
    <PointSet name="placeholder"><Input>x</Input></PointSet>
    <PointSet name="samples"><Input>x</Input><Output>y</Output></PointSet>
  </DataObjects>
  <OutStreams>
    <Print name="samples"><type>csv</type><source>samples</source></Print>
  </OutStreams>
  <Steps>
    <MultiRun name="sample">
      <Input class="DataObjects" type="PointSet">placeholder</Input>
      <Model class="Models" type="ExternalModel">model</Model>
      <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
      <Output class="DataObjects" type="PointSet">samples</Output>
    </MultiRun>
    <IOStep name="write">
      <Input class="DataObjects" type="PointSet">samples</Input>
      <Output class="OutStreams" type="Print">samples</Output>
    </IOStep>
  </Steps>
</Simulation>
"""

# a second MonteCarlo deck: Normal distribution, no Print, a Plot naming its data inline
MC_PLOT = """<Simulation>
  <Distributions><Normal name="n1"><mean>0</mean><sigma>1</sigma></Normal></Distributions>
  <Samplers><MonteCarlo name="mc"><variable name="x"><distribution>n1</distribution></variable></MonteCarlo></Samplers>
  <Models><ExternalModel name="model" subType=""/></Models>
  <DataObjects><PointSet name="out"/></DataObjects>
  <OutStreams>
    <Plot name="scatter" subType="GeneralPlot">
      <plotSettings><plot><type>scatter</type><x>out|Input|x</x><y>out|Output|y</y></plot></plotSettings>
    </Plot>
  </OutStreams>
  <Steps>
    <MultiRun name="run">
      <Input class="DataObjects" type="PointSet">out</Input>
      <Model class="Models" type="ExternalModel">model</Model>
      <Sampler class="Samplers" type="MonteCarlo">mc</Sampler>
      <Output class="DataObjects" type="PointSet">out</Output>
      <Output class="OutStreams" type="Plot">scatter</Output>
    </MultiRun>
  </Steps>
</Simulation>
"""

# a ROM trained on Grid samples; its distributions come from an ExternalXML file
ROM = """<Simulation>
  <ExternalXML node="Distributions" xmlToLoad="dists.xml"/>
  <Samplers><Grid name="grid"><variable name="x"><distribution>u2</distribution></variable></Grid></Samplers>
  <Models>
    <ExternalModel name="model" subType=""/>
    <ROM name="rom" subType="GaussPolynomialRom"/>
  </Models>
  <DataObjects><PointSet name="train"/></DataObjects>
  <OutStreams><Print name="dump"><source>train</source></Print></OutStreams>
  <Steps>
    <MultiRun name="sample">
      <Input class="DataObjects" type="PointSet">train</Input>
      <Model class="Models" type="ExternalModel">model</Model>
      <Sampler class="Samplers" type="Grid">grid</Sampler>
      <Output class="DataObjects" type="PointSet">train</Output>
    </MultiRun>
    <RomTrainer name="train">
      <Input class="DataObjects" type="PointSet">train</Input>
      <Output class="Models" type="ROM">rom</Output>
    </RomTrainer>
  </Steps>
</Simulation>
"""
DISTS = '<Distributions><Uniform name="u2"><lowerBound>0</lowerBound><upperBound>1</upperBound></Uniform></Distributions>'


def _write(path, text):
  """
    @ In, path, Path, file to write (folders created)
    @ In, text, str, content
    @ Out, path, Path, the file
  """
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text, encoding='utf-8')
  return path


@pytest.fixture
def decks(tmp_path):
  """
    A small deck tree: a guide folder and a test folder, plus files that must be skipped or counted.
    @ In, tmp_path, Path, pytest temporary folder
    @ Out, sources, list, [(label, folder)]
  """
  guide = tmp_path / 'guide'
  tests = tmp_path / 'tests'
  _write(guide / 'uq.xml', UQ)
  _write(tests / 'mc' / 'plot.xml', MC_PLOT)
  _write(tests / 'rom' / 'rom.xml', ROM)
  _write(tests / 'rom' / 'dists.xml', DISTS)                     # not a deck (root is <Distributions>)
  _write(tests / 'broken' / 'bad.xml', '<Simulation><Steps>')   # parse error
  _write(tests / 'mc' / 'gold' / 'copy.xml', UQ)                # gold copies are never mined
  _write(tests / 'ErrorChecks' / 'err.xml', UQ)                 # decks written to fail are never mined
  return [('guide', guide), ('test', tests)]


@pytest.fixture
def index(decks):
  """
    @ In, decks, list, sources from the decks fixture
    @ Out, index, dict, index built from them, with UQ as the only template
  """
  return companions.buildIndex(decks, templates=[{'id': 'uq', 'title': 'UQ', 'variants': [{'prefill': {}, 'xml': UQ}]}])


def _find(items, **want):
  """
    @ In, items, list, suggestions
    @ In, want, dict, fields to match
    @ Out, item, dict or None, the first suggestion with those fields
  """
  return next((s for s in items if all(s.get(k) == v for k, v in want.items())), None)


def testMiningStats(index):
  """ Decks, non-decks, parse errors and skipped folders are counted as they should be. """
  stats = index['stats']
  assert stats['decks'] == 3
  assert stats['bySource'] == {'guide': 1, 'test': 2}
  assert stats['notDeck'] == 1
  assert stats['parseErrors'] == 1
  assert stats['externalUnresolved'] == 0
  assert not any('gold' in d or 'ErrorChecks' in d for d in index['decks'])
  assert index['types']['Samplers|MonteCarlo|*'] == 2
  assert index['types']['Models|ROM|GaussPolynomialRom'] == 1
  json.dumps(index)   # the index is cached as JSON


def testMonteCarloSuggestions(index):
  """ A MonteCarlo is offered its distributions, its MultiRun, the PointSet it fills and a Print. """
  items = companions.suggest('Samplers', 'MonteCarlo', index=index, limit=20)
  dist = _find(items, relation='uses', block='Distributions')
  # each deck has one distribution type: any distribution is in both decks (roleShare), each type in one
  assert dist is not None and dist['port'] == 'distribution' and dist['roleShare'] == 1.0 and dist['of'] == 2
  assert dist['share'] == 0.5 and dist['decks'] == 1 and [a['decks'] for a in dist['alternatives']] == [1]
  assert {dist['type']} | {a['type'] for a in dist['alternatives']} == {'Uniform', 'Normal'}
  step = _find(items, relation='usedBy', block='Steps', type='MultiRun')
  assert step is not None and step['port'] == 'Sampler' and step['share'] == 1.0 and step['templates'] == ['uq']
  pointSet = _find(items, block='DataObjects', type='PointSet')
  assert pointSet is not None and pointSet['relation'] == 'cooccurs' and pointSet['share'] == 1.0
  assert pointSet['via']['step'] == 'MultiRun' and pointSet['via']['anchorRole'] == 'Sampler'
  printer = _find(items, block='OutStreams', type='Print')
  assert printer is not None and printer['share'] == 0.5 and printer['decks'] == 1
  assert all(0 < s['share'] <= s['roleShare'] <= 1 for s in items)
  assert [s['roleShare'] for s in items] == sorted((s['roleShare'] for s in items), reverse=True)
  # examples come from the guide first and are repo-relative or absolute paths of real decks
  assert step['examples'][0].endswith('guide/uq.xml') and len(step['examples']) == 2


def testStructuralLinksFromEveryKindOfReference(index):
  """ Plain names (<source>), Plot settings ("out|Output|y") and ExternalXML distributions are links. """
  printer = companions.suggest('OutStreams', 'Print', index=index, limit=20)
  assert _find(printer, relation='uses', block='DataObjects', port='source')['share'] == 1.0
  plot = companions.suggest('OutStreams', 'Plot', index=index, limit=20)
  assert _find(plot, relation='uses', block='DataObjects', port='source') is not None
  grid = companions.suggest('Samplers', 'Grid', index=index, limit=20)
  assert _find(grid, relation='uses', block='Distributions', type='Uniform') is not None


def testSubTypeAnchor(index):
  """ A ROM subType anchors its own stats; an unseen subType falls back to the type. """
  rom = companions.suggest('Models', 'ROM', 'GaussPolynomialRom', index=index, limit=20)
  trainer = _find(rom, relation='usedBy', block='Steps', type='RomTrainer')
  assert trainer is not None and trainer['port'] == 'Output' and trainer['share'] == 1.0
  fallback = companions.suggest('Models', 'ROM', 'NoSuchRom', index=index, limit=20)
  assert _find(fallback, relation='usedBy', type='RomTrainer') is not None
  assert companions.suggest('Samplers', 'NoSuchSampler', index=index) == []


def testDeckEntitiesDropSatisfiedSuggestions(index):
  """ What the deck already has is not suggested again, unless asked. """
  have = [{'block': 'Samplers', 'type': 'MonteCarlo'}, {'block': 'OutStreams', 'type': 'Print'},
          ['Steps', 'MultiRun']]
  items = companions.suggest('Samplers', 'MonteCarlo', deckEntities=have, index=index, limit=20)
  assert _find(items, type='Print') is None and _find(items, type='MultiRun') is None
  assert _find(items, block='Distributions') is not None
  every = companions.suggest('Samplers', 'MonteCarlo', deckEntities=have, index=index, limit=20, includeSatisfied=True)
  assert _find(every, type='Print') is not None
  assert len(companions.suggest('Samplers', 'MonteCarlo', index=index, limit=2)) == 2


def testTemplateMatch(index):
  """ A partial deck that fits inside a template is offered it, with what is still missing. """
  matches = companions.templateMatch([{'block': 'Samplers', 'type': 'MonteCarlo'},
                                      {'block': 'Distributions', 'type': 'Normal'}], index=index)
  assert [m['id'] for m in matches] == ['uq']
  match = matches[0]
  assert match['matched'] == 2 and 0 < match['score'] < 1
  assert {'block': 'Steps', 'type': 'MultiRun', 'subType': None} in match['missing']
  assert companions.templateMatch([{'block': 'Samplers', 'type': 'Grid'}], index=index) == []
  assert companions.templateMatch([], index=index) == []


def testParseEntities():
  """ The entities query parameter is a JSON list; anything else is refused. """
  assert companions.parseEntities('[{"block": "Models", "type": "ROM", "subType": ""}]') == \
    [{'block': 'Models', 'type': 'ROM', 'subType': None}]
  assert companions.parseEntities(None) == []
  with pytest.raises(ValueError):
    companions.parseEntities('{"block": "Models"}')
  with pytest.raises(ValueError):
    companions.parseEntities('not json')


def testCacheAndFingerprint(decks, tmp_path, monkeypatch):
  """ The index is cached as JSON, reused while the fingerprint holds, and rebuilt when a deck is added. """
  monkeypatch.setenv('RAVEN_STUDIO_CACHE', str(tmp_path / 'cache'))
  monkeypatch.setattr(companions, 'defaultSources', lambda: decks)
  monkeypatch.setattr(companions, 'TEMPLATES', tmp_path / 'noTemplates')
  monkeypatch.setattr(companions, '_templateDecks', lambda: [])
  monkeypatch.setattr(companions, '_INDEX', {'data': None, 'checked': 0.0, 'cacheFile': None})
  first = companions.getIndex()
  assert companions.cacheFile().is_file() and first['stats']['decks'] == 3
  assert first['buildSeconds'] >= 0
  # a fresh process reads the cache instead of mining again
  monkeypatch.setattr(companions, '_INDEX', {'data': None, 'checked': 0.0, 'cacheFile': None})
  realBuild = companions.buildIndex
  monkeypatch.setattr(companions, 'buildIndex', lambda *a, **k: pytest.fail('rebuilt despite a valid cache'))
  assert companions.getIndex()['fingerprint'] == first['fingerprint']
  monkeypatch.setattr(companions, 'buildIndex', realBuild)
  monkeypatch.setattr(companions, '_INDEX', {'data': None, 'checked': 0.0, 'cacheFile': None})
  _write(decks[1][1] / 'more' / 'uq2.xml', UQ)
  later = time.time() + 5
  os.utime(decks[1][1] / 'more' / 'uq2.xml', (later, later))
  rebuilt = companions.getIndex()
  assert rebuilt['fingerprint'] != first['fingerprint'] and rebuilt['stats']['decks'] == 4


SPEC = """[Tests]
 [./ok]
  type = 'RavenFramework'
  input = 'ok.xml'   # a comment
  csv = 'ok/out.csv'
 [../]
 [./errors]
  type = 'RavenErrors'
  input = 'raises.xml'
  expect_err = 'a # inside quotes is not a comment'
 [../]
 [./inverted]
  type = 'RavenFramework'
  input = sub/inverted.xml
  [./csv]
   type = OrderedCSV
   output = 'x.csv'
   expected_fail = true
  [../]
  expected_fail = true
 [../]
 [./notInverted]
  type = 'RavenFramework'
  input = 'falseFlag.xml'
  expected_fail = false
 [../]
 [./bothWays]
  type = 'RavenErrors'
  input = 'both.xml'
  expect_err = 'boom'
 [../]
 [./bothWaysOk]
  type = 'RavenFramework'
  input = 'both.xml'
 [../]
 [./differExpectsFailure]
  type = 'RavenFramework'
  input = 'differOnly.xml'
  [./csv]
   type = OrderedCSV
   expected_fail = true
  [../]
 [../]
[]
"""


def testReadSpec(tmp_path):
  """ A rook spec is read the way rook reads it: tests are the top blocks, differs are skipped. """
  spec = _write(tmp_path / 'tests', SPEC)
  tests = {t['name']: t for t in companions.readSpec(spec)}
  assert list(tests) == ['ok', 'errors', 'inverted', 'notInverted', 'bothWays', 'bothWaysOk', 'differExpectsFailure']
  assert tests['ok'] == {'name': 'ok', 'type': 'RavenFramework', 'input': 'ok.xml', 'csv': 'ok/out.csv'}
  assert tests['errors']['expect_err'] == 'a # inside quotes is not a comment'
  assert tests['inverted']['input'] == 'sub/inverted.xml' and 'output' not in tests['inverted']
  fails = {name for name, t in tests.items() if companions.expectsFailure(t)}
  assert fails == {'errors', 'inverted', 'bothWays'}
  assert companions.readSpec(tmp_path / 'missing') == []


def testDecksMeantToFailAreNotMined(tmp_path):
  """
    Regression: decks that RAVEN's own test specs expect to fail (RavenErrors tests, expected_fail)
    fed the companion graph and the palette blocks. They are dropped; a deck that another test runs
    normally, and decks no spec names, stay.
  """
  folder = tmp_path / 'tests'
  _write(folder / 'tests', SPEC)
  for name in ('ok.xml', 'raises.xml', 'sub/inverted.xml', 'falseFlag.xml', 'both.xml', 'differOnly.xml', 'unlisted.xml'):
    _write(folder / name, UQ)
  _write(folder / 'sub' / 'tests', "[Tests]\n [./child]\n  type = 'RavenErrors'\n  input = 'child.xml'\n  expect_err = 'x'\n [../]\n[]\n")
  _write(folder / 'sub' / 'child.xml', UQ)
  kept, specs, dropped = companions._scan(folder)
  assert sorted(p.relative_to(folder).as_posix() for p in dropped) == ['raises.xml', 'sub/child.xml', 'sub/inverted.xml']
  assert sorted(p.relative_to(folder).as_posix() for p in kept) == \
    ['both.xml', 'differOnly.xml', 'falseFlag.xml', 'ok.xml', 'unlisted.xml']
  assert len(specs) == 2
  idx = companions.buildIndex([('test', folder)], templates=[])
  assert idx['stats']['decks'] == 5 and idx['stats']['expectedFail'] == 3
  assert not any(d.endswith(('raises.xml', 'inverted.xml', 'child.xml')) for d in idx['decks'])
  # a spec that newly marks a deck as meant to fail changes the fingerprint
  stamp = companions.fingerprint([('test', folder)], templateDir=None)
  spec = folder / 'tests'
  spec.write_text(SPEC.replace("input = 'ok.xml'", "input = 'ok.xml'\n  expected_fail = true"), encoding='utf-8')
  later = time.time() + 5
  os.utime(spec, (later, later))
  assert companions.fingerprint([('test', folder)], templateDir=None) != stamp
  assert 'ok.xml' in {p.name for p in companions._scan(folder)[2]}


def testRoutes(index, monkeypatch):
  """ The routes return the suggestions and template matches, and refuse a bad entities list. """
  pytest.importorskip('fastapi')
  from fastapi.testclient import TestClient
  from webui.backend.app import app
  monkeypatch.setattr(companions, 'getIndex', lambda refresh=False: index)
  client = TestClient(app)
  got = client.get('/api/companions', params={'block': 'Samplers', 'type': 'MonteCarlo', 'limit': 3})
  assert got.status_code == 200
  body = got.json()
  assert len(body) == 3 and all(set(s) >= {'block', 'type', 'subType', 'relation', 'port', 'share', 'decks', 'examples'} for s in body)
  have = json.dumps([{'block': 'OutStreams', 'type': 'Print'}])
  got = client.get('/api/companions', params={'block': 'Samplers', 'type': 'MonteCarlo', 'entities': have, 'limit': 20})
  assert _find(got.json(), type='Print') is None
  got = client.get('/api/companions/templates', params={'entities': json.dumps([['Samplers', 'MonteCarlo']])})
  assert got.status_code == 200 and got.json()[0]['id'] == 'uq'
  assert client.get('/api/companions', params={'block': 'Samplers', 'type': 'MonteCarlo', 'entities': '{'}).status_code == 400


def _romDeck(sampler, roms, extra=''):
  """
    @ In, sampler, str, sampler tag
    @ In, roms, list, ROM subTypes in the deck
    @ In, extra, str, optional, more Models entities
    @ Out, xml, str, a deck with that sampler and those ROMs
  """
  models = ''.join(f'<ROM name="rom{i}" subType="{sub}"/>' for i, sub in enumerate(roms))
  return (f'<Simulation><Samplers><{sampler} name="s"/></Samplers><Models>{models}{extra}</Models>'
          '<DataObjects><PointSet name="d"/></DataObjects></Simulation>')


def testTypeLevelSuggestionsAreNotLabelledWithOneSubType(tmp_path):
  """
    Regression: a ROM suggestion counted over every ROM subType was labelled with the most common
    subType ("ROM/MSR, 198 decks" when only 26 had an MSR). A type seen with several subTypes is
    reported type-level, its count is a union (a deck with two subTypes counts once), and its subTypes
    follow as alternatives, most common first.
  """
  folder = tmp_path / 'decks'
  _write(folder / 'a.xml', _romDeck('MonteCarlo', ['MSR', 'ARMA']))
  _write(folder / 'b.xml', _romDeck('MonteCarlo', ['ARMA']))
  _write(folder / 'c.xml', _romDeck('MonteCarlo', ['SVR'], '<ExternalModel name="m" subType=""/>'))
  _write(folder / 'd.xml', _romDeck('MonteCarlo', [], '<ExternalModel name="m" subType=""/>'))
  _write(folder / 'e.xml', _romDeck('Grid', ['MSR']))
  idx = companions.buildIndex([('test', folder)], templates=[])
  items = companions.suggest('Samplers', 'MonteCarlo', index=idx, limit=20)
  rom = _find(items, block='Models', type='ROM')
  assert rom['subType'] is None and rom['decks'] == 3 and rom['share'] == 0.75 and rom['of'] == 4
  assert [(a['type'], a['subType'], a['decks']) for a in rom['alternatives']] == \
    [('ROM', 'ARMA', 2), ('ROM', 'MSR', 1), ('ROM', 'SVR', 1)]
  assert len(rom['examples']) == 3
  external = _find(items, block='Models', type='ExternalModel')
  assert external['subType'] is None and external['decks'] == 2 and external['alternatives'] == []
  # a type seen with one subType only is reported with it
  grid = _find(companions.suggest('Samplers', 'Grid', index=idx), block='Models', type='ROM')
  assert grid['subType'] == 'MSR' and grid['decks'] == 1 and grid['alternatives'] == []


@pytest.fixture(scope='module')
def realIndex():
  """
    @ In, None
    @ Out, index, dict, the index of this checkout's decks (no templates)
  """
  return companions.buildIndex(templates=[])


def testRealCountsMatchDirectCounts(realIndex):
  """ Every Models type and subType offered for a MonteCarlo matches a direct count over the same decks. """
  import xml.etree.ElementTree as ET
  from ravenframework.utils import xmlUtils
  decks, failed = [], 0
  for rel in realIndex['decks']:
    path = ROOT / rel
    root = ET.parse(path).getroot()
    try:
      xmlUtils.expandExternalXML(root, str(path.parent))   # RAVEN's own include expansion, not ours
    except Exception:
      failed += 1
    decks.append({(b.tag, e.tag, (e.get('subType') or '').strip()) for b in root if b.tag in companions.ENTITY_BLOCKS
                  for e in b if isinstance(e.tag, str)})
  def count(etype, subType):
    return sum(any(k[:2] == ('Samplers', 'MonteCarlo') for k in d) and
               any(k[:2] == ('Models', etype) and (subType is None or k[2] == subType) for k in d) for d in decks)
  items = [s for s in companions.suggest('Samplers', 'MonteCarlo', index=realIndex, limit=50)
           if s['block'] == 'Models' and s['relation'] == 'cooccurs']
  assert items, 'no Models suggestions for MonteCarlo'
  anchor = sum(any(k[:2] == ('Samplers', 'MonteCarlo') for k in d) for d in decks)
  assert abs(items[0]['of'] - anchor) <= failed
  for s in items:
    assert abs(s['decks'] - count(s['type'], s['subType'])) <= failed, s
    subTypes = {k[2] for d in decks if any(k[:2] == ('Samplers', 'MonteCarlo') for k in d)
                for k in d if k[:2] == ('Models', s['type'])}
    assert (s['subType'] is None) == (len(subTypes) > 1 or subTypes == {''}), s
    for alt in s['alternatives']:
      assert abs(alt['decks'] - count(alt['type'], alt['subType'] or '')) <= failed, (s['type'], alt)
    assert [a['decks'] for a in s['alternatives']] == sorted((a['decks'] for a in s['alternatives']), reverse=True)


def testRealDecks(realIndex):
  """ On this checkout's decks, a MonteCarlo is offered distributions, a MultiRun and a PointSet/HistorySet. """
  idx = realIndex
  assert idx['stats']['decks'] > 100
  assert not any(d.startswith('plugins/') for d in idx['decks'])
  # decks RAVEN's own specs expect to fail are not mined (tests/framework/tests marks this one expected_fail)
  assert idx['stats']['expectedFail'] > 0 and 'tests/framework/test_simple_fail_csv.xml' not in idx['decks']
  items = companions.suggest('Samplers', 'MonteCarlo', index=idx, limit=8)
  blocks = {(s['block'], s['type']) for s in items}
  assert any(b == 'Distributions' for b, _ in blocks)
  assert ('Steps', 'MultiRun') in blocks
  assert ('DataObjects', 'PointSet') in blocks or ('DataObjects', 'HistorySet') in blocks
  assert all(0 < s['share'] <= 1 for s in items)

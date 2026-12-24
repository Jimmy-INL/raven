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
  Every workflow template, built with its form's default answers, is a complete deck: RAVEN's
  validator accepts it, every reference resolves to an entity in the deck, and no required setting
  is left empty. The reference and required-field rules are the ones the Studio canvas shows live
  (frontend lib/graph.ts refsOf, lib/issues.ts missingFields and the required Step connections),
  applied here to the XML.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import re
import sys
import xml.etree.ElementTree as ET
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

client = TestClient(app)
CATALOG = client.get('/api/workflows').json()

ENTITY_BLOCKS = ('Steps', 'Samplers', 'Optimizers', 'Models', 'Distributions', 'DataObjects',
                 'OutStreams', 'Functions', 'Metrics', 'Files', 'Databases')
# plain-name references RAVEN resolves by name (lib/graph.ts NAME_REFS), with where they must resolve.
# <source> outside an OutStream and <function> can also be a literal, so only these are required to resolve.
NAME_REFS = {'distribution': ('Distributions',)}
OUTSTREAM_SOURCE = ('DataObjects', 'Databases')
# plot settings name their data inline: <x>samples|Input|v0</x>
PIPE_REF = re.compile(r'^\s*([A-Za-z_][\w.-]*)\|(Input|Output|input|output)\b')
# Step connections RAVEN requires (lib/graph.ts STEP_REQUIRED)
STEP_REQUIRED = {'MultiRun': ('Input', 'Model', 'Output'), 'SingleRun': ('Input', 'Model', 'Output'),
                 'RomTrainer': ('Input', 'Output'), 'PostProcess': ('Input', 'Model', 'Output'),
                 'IOStep': ('Input', 'Output')}

MODEL = 'def run(raven, inputs):\n  raven.y = raven.a * 2. + raven.b\n'
DATA = 'a,b,y\n' + ''.join(f'{i / 10},{1 - i / 10},{3 * i / 10 + 1}\n' for i in range(11))


def defaultAnswers(workflow):
  """
    The answers a user gives by accepting every default and filling only what has none: a model
    with inputs a, b and output y (model.py), or a data file with columns a, b, y (runs.csv).
    @ In, workflow, dict, catalog entry
    @ Out, dict, answers keyed by field name
  """
  answers = {}
  for f in workflow['fields']:
    kind, name = f['kind'], f['name']
    if f['default'] not in (None, ''):
      answers[name] = f['default']
    elif kind == 'model':
      answers[name] = 'model.py'
    elif kind == 'data':
      answers[name] = 'runs.csv'
    elif kind == 'variables':
      dist = (f.get('distributions') or list(workflow['distributions']))[0]
      params = {p['name']: p['default'] for p in workflow['distributions'][dist]}
      answers[name] = [{'name': n, 'distribution': dist, 'params': params} for n in ('a', 'b')]
    elif kind == 'bounds':
      answers[name] = [{'name': n, 'lower': 0., 'upper': 1.} for n in ('a', 'b')]
    elif kind == 'names':
      answers[name] = ['y'] if name in ('outputs', 'objectives') or f.get('source') else ['a', 'b']
    elif kind == 'text' and f.get('source'):
      answers[name] = 'y'
    elif f['required']:
      raise AssertionError(f'{workflow["id"]}: no default answer for required {kind} field "{name}"; teach defaultAnswers')
  return answers


def entitiesOf(root):
  """
    @ In, root, ET.Element, the Simulation node
    @ Out, list, (block, type, name, node) of every named entity
  """
  out = []
  for block in root:
    if block.tag in ENTITY_BLOCKS:
      out.extend((block.tag, e.tag, e.get('name', ''), e) for e in block if isinstance(e.tag, str))
  return out


def danglingRefs(root):
  """
    References that do not resolve to an entity in the deck (lib/graph.ts refsOf, strict).
    @ In, root, ET.Element, the Simulation node
    @ Out, list, str, one message per broken reference
  """
  entities = entitiesOf(root)
  def find(name, blocks, type=None):
    return [e for e in entities if e[2] == name and e[0] in blocks and (not type or e[1] == type)]
  problems = []
  for block, etype, name, node in entities:
    where = f'{block}.{etype}[{name}]'
    for c in node.iter():
      if c is node:
        continue
      text = (c.text or '').strip()
      if c.get('class') is not None and c.get('type') is not None and not len(c):
        if not text:
          problems.append(f'{where}: <{c.tag} class="{c.get("class")}"> names nothing')
        elif not find(text, (c.get('class'),), c.get('type')):
          problems.append(f'{where}: <{c.tag}> points at {c.get("class")}/{c.get("type")} "{text}", which is not in the deck')
      elif c.tag in NAME_REFS and not len(c) and not find(text, NAME_REFS[c.tag]):
        problems.append(f'{where}: <{c.tag}> points at "{text}", which is not in {"/".join(NAME_REFS[c.tag])}')
      elif block == 'OutStreams' and c.tag == 'source' and not len(c):
        missing = [s.strip() for s in text.split(',') if not find(s.strip(), OUTSTREAM_SOURCE)]
        if not text or missing:
          problems.append(f'{where}: <source> {missing or "is empty"} not in DataObjects/Databases')
      elif block == 'OutStreams' and not len(c):
        m = PIPE_REF.match(c.text or '')
        if m and not find(m.group(1), ('DataObjects',)):
          problems.append(f'{where}: <{c.tag}>{text}</{c.tag}> reads data object "{m.group(1)}", which is not in the deck')
    if block == 'Steps':
      roles = {c.tag for c in node if (c.text or '').strip()}
      missing = [r for r in STEP_REQUIRED.get(etype, ()) if r not in roles]
      if missing:
        problems.append(f'{where}: no {", ".join(missing)} connection')
  steps = {e[2] for e in entities if e[0] == 'Steps'}
  sequence = root.findtext('RunInfo/Sequence') or ''
  for step in (s.strip() for s in sequence.split(',')):
    if step not in steps:
      problems.append(f'RunInfo.Sequence names step "{step}", which is not in Steps')
  return problems


def _emptyAllowed(name, node):
  """
    Attributes RAVEN reads as given even when empty (lib/issues.ts emptyAllowed).
    @ In, name, str, attribute
    @ In, node, ET.Element, node holding it
    @ Out, bool, True when empty is a valid value
  """
  return name == 'subType' or (name == 'type' and node.get('class') == 'Files')


def missingFields(node, spec, trail=''):
  """
    Settings the spec requires that are missing or empty (lib/issues.ts missingFields).
    @ In, node, ET.Element, deck node
    @ In, spec, dict, its spec (schema.describeNode shape)
    @ In, trail, str, optional, path so far
    @ Out, list, str, the missing fields
  """
  out = []
  for a in spec['attributes']:
    value = node.get(a['name'])
    if a['required'] and (value is None or (not value.strip() and not _emptyAllowed(a['name'], node))):
      out.append(f'{trail}@{a["name"]}')
  if spec['contentType']['type'] and not spec['children'] and not len(node) and not (node.text or '').strip() and trail:
    out.append(trail[:-3])   # a leaf left empty
  for c in spec['children']:
    present = [n for n in node if n.tag == c['name']]
    required = (c.get('minOccurs') or 0) > 0
    if required and not present and not any(a['name'] == 'class' for a in c['attributes']):
      out.append(f'{trail}{c["name"]}')
    for p in present:
      out.extend(m for m in missingFields(p, c, f'{trail}{c["name"]} / ') if m != f'{trail}{c["name"]}' or required)
  return out


def entitySpec(block, etype, subType):
  """
    The spec the Studio inspector uses for an entity (falls back to the entity's own spec for an
    unknown subType, like the frontend).
    @ In, block, str, block
    @ In, etype, str, entity type
    @ In, subType, str or None, subType
    @ Out, dict or None, spec, None when Studio has none
  """
  params = {'subType': subType} if subType else {}
  got = client.get(f'/api/schema/entity/{block}/{etype}', params=params)
  if got.status_code == 404 and subType:
    got = client.get(f'/api/schema/entity/{block}/{etype}')
  return got.json() if got.status_code == 200 else None


def emptyRequired(root):
  """
    @ In, root, ET.Element, the Simulation node
    @ Out, list, str, required settings left empty, per entity and in RunInfo
  """
  problems = []
  for block, etype, name, node in entitiesOf(root):
    spec = entitySpec(block, etype, node.get('subType') or None)
    problems.extend(f'{block}.{etype}[{name}]: {m} is required' for m in missingFields(node, spec) if spec)
  runInfo = root.find('RunInfo')
  got = client.get('/api/schema/block/RunInfo')
  if runInfo is not None and got.status_code == 200:
    problems.extend(f'RunInfo: {m} is required' for m in missingFields(runInfo, got.json()))
  return problems


@pytest.fixture(scope='module')
def deckFolder(tmp_path_factory):
  """
    A deck folder holding the model and the data file the templates' answers name.
    @ In, tmp_path_factory, pytest fixture
    @ Out, Path, the folder
  """
  folder = tmp_path_factory.mktemp('workflows')
  (folder / 'model.py').write_text(MODEL)
  (folder / 'runs.csv').write_text(DATA)
  return folder


@pytest.fixture(scope='module')
def built(deckFolder):
  """
    Every template built once with its default answers.
    @ In, deckFolder, Path, fixture
    @ Out, dict, workflow id -> build result
  """
  out = {}
  for w in CATALOG:
    response = client.post(f'/api/workflows/{w["id"]}', json={'answers': defaultAnswers(w), 'dir': str(deckFolder)})
    assert response.status_code == 200, f'{w["id"]}: {response.status_code} {response.text}'
    out[w['id']] = response.json()
  return out


IDS = [w['id'] for w in CATALOG]


def testCatalogIsNotEmpty():
  assert len(IDS) >= 10 and len(set(IDS)) == len(IDS)


@pytest.mark.parametrize('wid', IDS)
def testTemplateBuildsWithoutWarnings(built, wid):
  assert built[wid]['warnings'] == []


@pytest.mark.parametrize('wid', IDS)
def testTemplateIsValid(built, wid):
  validation = built[wid]['validation']
  assert validation['ok'], validation['errors']


@pytest.mark.parametrize('wid', IDS)
def testTemplateReferencesResolve(built, wid):
  assert danglingRefs(ET.fromstring(built[wid]['xml'])) == []


@pytest.mark.parametrize('wid', IDS)
def testTemplateHasNoEmptyRequiredSetting(built, wid):
  assert emptyRequired(ET.fromstring(built[wid]['xml'])) == []


def testChecksCatchBrokenDecks():
  # the checks themselves: a deck with a dangling reference, an empty reference and an empty required field
  deck = ET.fromstring(
    '<Simulation><RunInfo><WorkingDir>w</WorkingDir><Sequence>s, gone</Sequence></RunInfo>'
    '<Steps><MultiRun name="s"><Input class="DataObjects" type="PointSet">p</Input>'
    '<Model class="Models" type="ExternalModel"></Model>'
    '<Sampler class="Samplers" type="MonteCarlo">nope</Sampler></MultiRun></Steps>'
    '<Samplers><MonteCarlo name="mc"><samplerInit><limit>3</limit></samplerInit>'
    '<variable name="a"><distribution>missingDist</distribution></variable></MonteCarlo></Samplers>'
    '<DataObjects><PointSet name="p"><Input>a</Input></PointSet></DataObjects>'
    '<OutStreams><Print name="out"><type>csv</type><source>q</source></Print></OutStreams>'
    '</Simulation>')
  problems = '\n'.join(danglingRefs(deck))
  for expected in ('names nothing', 'MonteCarlo "nope"', '"missingDist"', "['q']", 'Output connection', 'step "gone"'):
    assert expected in problems
  deck.find('DataObjects/PointSet').set('name', '')
  deck.find('RunInfo/WorkingDir').text = ''
  missing = '\n'.join(emptyRequired(deck))
  assert 'PointSet[]: @name is required' in missing and 'RunInfo: WorkingDir is required' in missing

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

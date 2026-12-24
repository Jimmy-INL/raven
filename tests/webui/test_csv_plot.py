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
  Tests for the quick-plot CSV route: a large printed CSV is thinned to evenly strided rows, and
  nothing outside the run's working directory can be read through it.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.pop('DISPLAY', None)

fastapi = pytest.importorskip('fastapi')
from fastapi.testclient import TestClient

from webui.backend import app as appModule
from webui.backend.runs import Run
from webui.backend.csvdata import sampleCsv

client = TestClient(appModule.app)


@pytest.fixture
def run(tmp_path):
  """ A finished run whose working directory holds a 1000-row CSV, with a secret file beside it. """
  work = tmp_path / 'work'
  work.mkdir()
  lines = ['x,y,label'] + [f'{i},{i * 0.5:.6e},"a, {i}"' for i in range(1000)]
  (work / 'out.csv').write_text('\n'.join(lines) + '\n')
  (work / 'notes.txt').write_text('not a table')
  (tmp_path / 'outside.csv').write_text('a,b\n1,2\n')
  r = Run('csvtest', 'csvtest', work / 'deck.xml', work / 'log.txt')
  r.workingDir = work
  r.status = 'done'
  appModule.RUNS._runs[r.id] = r
  yield r
  appModule.RUNS._runs.pop(r.id, None)


def testCsvRouteDownsamples(run):
  r = client.get(f'/api/runs/{run.id}/csv/out.csv?maxRows=300')
  assert r.status_code == 200
  body = r.json()
  assert body['columns'] == ['x', 'y', 'label']
  assert body['total'] == 1000
  assert body['step'] == 4
  assert len(body['rows']) == 250
  assert body['rows'][0] == ['0', '0.000000e+00', 'a, 0']
  assert body['rows'][1][0] == '4'


def testCsvRouteReturnsAllRowsWhenSmall(run):
  body = client.get(f'/api/runs/{run.id}/csv/out.csv').json()
  assert body['step'] == 1 and len(body['rows']) == 1000


def testCsvRouteRejectsPathTraversal(run):
  # a literal ../ is folded away by the URL layer before routing; it must never yield the file
  plain = client.get(f'/api/runs/{run.id}/csv/../outside.csv')
  assert plain.status_code != 200 or 'columns' not in plain.text
  assert client.get(f'/api/runs/{run.id}/csv/%2E%2E/outside.csv').status_code == 404
  assert client.get(f'/api/runs/{run.id}/csv/..%2Foutside.csv').status_code == 404
  outside = (run.workingDir.parent / 'outside.csv').resolve()
  assert client.get(f'/api/runs/{run.id}/csv/{outside}').status_code == 404


def testCsvRouteRejectsOtherFilesAndRuns(run):
  assert client.get(f'/api/runs/{run.id}/csv/notes.txt').status_code == 400
  assert client.get(f'/api/runs/{run.id}/csv/missing.csv').status_code == 404
  assert client.get('/api/runs/nosuchrun/csv/out.csv').status_code == 404


def testSampleCsvSkipsBlankLinesAndClampsRows(tmp_path):
  path = tmp_path / 't.csv'
  path.write_text('\na,b\n1,2\n\n3,4\n5,6\n')
  out = sampleCsv(path, maxRows=0)
  assert out['columns'] == ['a', 'b']
  assert out['total'] == 3
  assert len(out['rows']) == 1

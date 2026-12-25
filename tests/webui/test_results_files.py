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
  Tests for the Results view's folder routes: the output files of any run folder, a printed CSV
  thinned for plotting, and nothing outside the folder readable through them.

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

client = TestClient(appModule.app)

DECK = '''<Simulation>
  <RunInfo><WorkingDir>results</WorkingDir><Sequence>sample</Sequence></RunInfo>
</Simulation>
'''


@pytest.fixture
def folder(tmp_path):
  """ A run folder written by deck.xml beside it, with a secret file outside the folder. """
  (tmp_path / 'study.xml').write_text(DECK)
  work = tmp_path / 'results'
  work.mkdir()
  lines = ['x,y'] + [f'{i},{i * 2}' for i in range(1000)]
  (work / 'out.csv').write_text('\n'.join(lines) + '\n')
  (work / 'plot.png').write_bytes(b'\x89PNG\r\n\x1a\n')
  (work / 'notes.txt').write_text('a note')
  (work / 'sub').mkdir()
  (work / 'sub' / 'more.csv').write_text('a,b\n1,2\n')
  (work / '.dashboard').mkdir()
  (work / '.dashboard' / 'preview.webp').write_bytes(b'RIFF')
  (tmp_path / 'secret.csv').write_text('k,v\n1,2\n')
  return work


def testListingFindsOutputsAndTheDeck(folder):
  r = client.get('/api/results/files', params={'run': str(folder)})
  assert r.status_code == 200
  body = r.json()
  paths = [f['path'] for f in body['files']]
  assert set(paths) == {'out.csv', 'plot.png', 'notes.txt', 'sub/more.csv'}
  assert paths[0] == 'plot.png'                 # plots first
  assert body['folder'] == str(folder.resolve())
  assert body['deck'] == 'study.xml' and body['deckDir'] == str(folder.parent.resolve())
  assert body['runId'] is None and body['modified'] > 0 and body['truncated'] is False


def testListingNamesTheStudioRun(folder):
  r = Run('resultsrun', 'mine.xml', folder.parent / 'deck.xml', folder.parent / 'log.txt')
  r.workingDir = folder
  appModule.RUNS._runs[r.id] = r
  try:
    body = client.get('/api/results/files', params={'run': str(folder)}).json()
  finally:
    appModule.RUNS._runs.pop(r.id, None)
  assert body['deck'] == 'mine.xml' and body['runId'] == 'resultsrun'


def testFolderNotWrittenYetIsAnAnswer(tmp_path):
  """
    Regression: a run whose WorkingDir RAVEN has not made yet (it failed first, or wrote nothing) made
    the Results view log a 404. It is a normal answer now: exists False, no files, the writer if known.
  """
  missing = tmp_path / 'results'
  (tmp_path / 'study.xml').write_text(DECK)
  r = client.get('/api/results/files', params={'run': str(missing)})
  assert r.status_code == 200
  body = r.json()
  assert body['exists'] is False and body['files'] == [] and body['total'] == 0 and body['modified'] is None
  assert body['folder'] == str(missing.resolve()) and body['deck'] == 'study.xml'
  scan = client.get('/api/results/scan', params={'path': str(missing)})
  assert scan.status_code == 200
  assert scan.json() == {'folder': str(missing.resolve()), 'exists': False, 'decks': [], 'categories': [], 'figures': []}
  # nothing can be read from it, so its files stay 404
  assert client.get('/api/results/csv', params={'run': str(missing), 'path': 'out.csv'}).status_code == 404
  assert client.get('/api/results/file', params={'root': str(missing), 'path': 'out.csv'}).status_code == 404


def testExistingFolderSaysItExists(folder):
  assert client.get('/api/results/files', params={'run': str(folder)}).json()['exists'] is True
  assert 'exists' not in client.get('/api/results/scan', params={'path': str(folder)}).json()   # shape unchanged


def testBadFolderRequestsAre404(tmp_path):
  """ An empty or relative folder, a file in place of the folder, or a dangling symlink are still errors. """
  (tmp_path / 'afile').write_text('x')
  (tmp_path / 'dangling').symlink_to(tmp_path / 'gone')
  for bad in ('', 'relative/nope', str(tmp_path / 'afile'), str(tmp_path / 'dangling')):
    assert client.get('/api/results/files', params={'run': bad}).status_code == 404, bad
  for bad in ('relative/nope', str(tmp_path / 'afile'), str(tmp_path / 'dangling')):
    assert client.get('/api/results/scan', params={'path': bad}).status_code == 404, bad


def testCsvIsThinned(folder):
  r = client.get('/api/results/csv', params={'run': str(folder), 'path': 'out.csv', 'maxRows': 300})
  assert r.status_code == 200
  body = r.json()
  assert body['columns'] == ['x', 'y'] and body['total'] == 1000 and body['step'] == 4 and len(body['rows']) == 250
  assert client.get('/api/results/csv', params={'run': str(folder), 'path': 'sub/more.csv'}).json()['rows'] == [['1', '2']]
  assert client.get('/api/results/csv', params={'run': str(folder), 'path': 'notes.txt'}).status_code == 400


def testPathTraversalIsRejected(folder):
  secret = folder.parent / 'secret.csv'
  base = f'/api/results/csv?run={folder}'
  for bad in ['../secret.csv', '%2E%2E/secret.csv', '..%2Fsecret.csv', '%2E%2E%2Fsecret.csv', str(secret),
              '%2F' + str(secret).lstrip('/').replace('/', '%2F'), 'sub/../../secret.csv']:
    assert client.get(f'{base}&path={bad}').status_code == 404, bad
    assert client.get(f'/api/results/file?root={folder}&path={bad}').status_code == 404, bad


def testSymlinkOutOfTheFolderIsRejected(folder):
  link = folder / 'escape.csv'
  try:
    link.symlink_to(folder.parent / 'secret.csv')
  except OSError:
    pytest.skip('no symlinks here')
  (folder / 'outdir').symlink_to(folder.parent, target_is_directory=True)
  assert client.get('/api/results/csv', params={'run': str(folder), 'path': 'escape.csv'}).status_code == 404
  assert client.get('/api/results/csv', params={'run': str(folder), 'path': 'outdir/secret.csv'}).status_code == 404
  assert client.get('/api/results/file', params={'root': str(folder), 'path': 'escape.csv'}).status_code == 404
  paths = [f['path'] for f in client.get('/api/results/files', params={'run': str(folder)}).json()['files']]
  assert 'escape.csv' not in paths and not any(p.startswith('outdir/') for p in paths)


def testFileRouteStillServesInsideFiles(folder):
  r = client.get('/api/results/file', params={'root': str(folder), 'path': 'sub/more.csv'})
  assert r.status_code == 200 and r.text == 'a,b\n1,2\n'

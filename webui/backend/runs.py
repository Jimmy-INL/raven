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
  Run RAVEN on a deck from the GUI and follow it: one subprocess per run (the same raven_framework
  launcher a user types), log streamed to a file, status polled by the GUI. Relative paths in a deck
  (ModuleToLoad, Files, ExternalXML) resolve against the deck's folder, so a deck opened from disk
  is run from that folder.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get('RAVEN_STUDIO_RUNS', ROOT / 'webui_runs'))


class Run:
  """ One RAVEN run started from the GUI. """
  def __init__(self, runId, name, deckPath, logPath, ignoreVersions=False):
    """
      @ In, runId, str, unique id
      @ In, name, str, label shown in the GUI
      @ In, deckPath, Path, the input file RAVEN reads
      @ In, logPath, Path, combined stdout/stderr
      @ In, ignoreVersions, bool, optional, skip RAVEN's library version check (RAVEN_IGNORE_VERSIONS)
      @ Out, None
    """
    self.ignoreVersions = ignoreVersions
    self.id = runId
    self.name = name
    self.deckPath = deckPath
    self.logPath = logPath
    self.status = 'queued'
    self.returncode = None
    self.started = time.time()
    self.finished = None
    self.process = None

  def summary(self):
    """
      @ In, None
      @ Out, dict, JSON-ready status
    """
    end = self.finished or time.time()
    return {'id': self.id, 'name': self.name, 'status': self.status, 'returncode': self.returncode,
            'started': self.started, 'elapsed': round(end - self.started, 1), 'deck': str(self.deckPath),
            'ignoreVersions': self.ignoreVersions}


class RunManager:
  """ Starts, tracks, and stops RAVEN runs. """
  def __init__(self):
    """
      @ In, None
      @ Out, None
    """
    self._runs = {}
    self._lock = threading.Lock()

  def start(self, xml, name='deck', deckDir=None, ignoreVersions=False):
    """
      Write the deck and start RAVEN on it.
      @ In, xml, str, the deck
      @ In, name, str, optional, label
      @ In, deckDir, str, optional, folder the deck's relative paths resolve against
      @ In, ignoreVersions, bool, optional, skip RAVEN's library version check (RAVEN_IGNORE_VERSIONS=1)
      @ Out, run, Run, the started run
    """
    runId = uuid.uuid4().hex[:10]
    folder = RUNS / runId
    folder.mkdir(parents=True, exist_ok=True)
    base = Path(deckDir).resolve() if deckDir and Path(deckDir).is_dir() else folder
    deckPath = base / f'.studio_{runId}.xml'
    deckPath.write_text(xml, encoding='utf-8')
    run = Run(runId, name, deckPath, folder / 'run.log', ignoreVersions)
    with self._lock:
      self._runs[runId] = run
    threading.Thread(target=self._execute, args=(run,), daemon=True).start()
    return run

  def _execute(self, run):
    """
      Run RAVEN and record the outcome.
      @ In, run, Run, the run
      @ Out, None
    """
    # RAVEN_STUDIO_LAUNCHER: another launcher (tests, or a site wrapper that loads modules first)
    launcher = os.environ.get('RAVEN_STUDIO_LAUNCHER', str(ROOT / 'raven_framework'))
    command = [*launcher.split(), str(run.deckPath)]
    env = dict(os.environ)
    env.pop('DISPLAY', None)
    if run.ignoreVersions:
      env['RAVEN_IGNORE_VERSIONS'] = '1'   # RAVEN's own switch (scripts/library_handler.py)
    with open(run.logPath, 'w', encoding='utf-8') as log:
      try:
        run.process = subprocess.Popen(command, cwd=str(run.deckPath.parent), stdout=log, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
        run.status = 'running'
        run.returncode = run.process.wait()
        if run.status != 'stopped':
          run.status = 'done' if run.returncode == 0 else 'failed'
      except OSError as err:
        log.write(f'could not start RAVEN: {err}\n')
        run.status = 'failed'
        run.returncode = -1
    run.finished = time.time()
    try:
      run.deckPath.unlink()
    except OSError:
      pass

  def stop(self, runId):
    """
      Stop a run and every process it started.
      @ In, runId, str, run id
      @ Out, stopped, bool, True if a live run was signalled
    """
    run = self._runs.get(runId)
    if run is None or run.process is None or run.process.poll() is not None:
      return False
    run.status = 'stopped'
    try:
      os.killpg(os.getpgid(run.process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
      return False
    return True

  def get(self, runId):
    """
      @ In, runId, str, run id
      @ Out, run, Run or None
    """
    return self._runs.get(runId)

  def all(self):
    """
      @ In, None
      @ Out, list, run summaries, newest first
    """
    with self._lock:
      runs = list(self._runs.values())
    return [r.summary() for r in sorted(runs, key=lambda r: -r.started)]

  def log(self, runId, offset=0):
    """
      Log text from a byte offset (the GUI polls with the offset it has).
      @ In, runId, str, run id
      @ In, offset, int, optional, bytes already read
      @ Out, chunk, dict, {'text', 'offset'}
    """
    run = self._runs.get(runId)
    if run is None or not run.logPath.exists():
      return {'text': '', 'offset': offset}
    with open(run.logPath, 'rb') as f:
      f.seek(offset)
      data = f.read(256 * 1024)
    return {'text': data.decode('utf-8', errors='replace'), 'offset': offset + len(data)}


if sys.platform == 'win32':   # pragma: no cover - RAVEN's launcher is a bash script
  RunManager.stop = lambda self, runId: False

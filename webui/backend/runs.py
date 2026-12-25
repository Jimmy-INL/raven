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
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# what the Outputs view can show, by extension
OUTPUT_KINDS = {
  '.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.gif': 'image', '.svg': 'image', '.webp': 'image',
  '.pdf': 'pdf', '.html': 'html', '.htm': 'html',
  '.csv': 'table', '.txt': 'text', '.xml': 'text', '.json': 'text', '.log': 'text',
}
MAX_OUTPUTS = 500
MAX_SCANNED = 20000     # files looked at when listing a folder (a browsed folder can be a whole tree)
MAX_DEPTH = 6
SKIP_DIRS = ('node_modules', '__pycache__')


def fileInside(root, relPath):
  """
    A file inside a folder, refusing anything that resolves outside it (`..`, absolute paths, symlinks).
    @ In, root, Path, the folder
    @ In, relPath, str, path relative to it
    @ Out, path, Path or None, the resolved file when it exists inside the folder
  """
  base = Path(root).resolve()
  path = (base / relPath).resolve()
  if base != path and base not in path.parents:
    return None
  return path if path.is_file() else None


def listOutputs(folder, since=None):
  """
    Output files in a folder and its subfolders (plots, printed CSVs, text, PDFs), plots first.
    Hidden files and folders (the dashboard's preview cache) are skipped, symlinks are not followed
    out of the folder, and the walk stops after MAX_SCANNED files so a large tree stays quick.
    @ In, folder, Path or None, the folder
    @ In, since, float, optional, only files modified at or after this time (epoch seconds)
    @ Out, outputs, dict, {'folder', 'files': [{'path', 'name', 'kind', 'size', 'modified'}], 'total', 'truncated'}
  """
  files = []
  truncated = False
  root = Path(folder).resolve() if folder is not None else None
  if root is not None and root.is_dir():
    scanned = 0
    for here, dirs, names in os.walk(root, followlinks=False):
      depth = len(Path(here).relative_to(root).parts)
      dirs[:] = [] if depth >= MAX_DEPTH else sorted(d for d in dirs if not d.startswith('.') and d not in SKIP_DIRS)
      for name in names:
        scanned += 1
        if scanned > MAX_SCANNED:
          truncated = True
          break
        kind = OUTPUT_KINDS.get(Path(name).suffix.lower())
        if kind is None or name.startswith('.'):
          continue
        path = Path(here) / name
        if path.is_symlink() and root not in path.resolve().parents:
          continue
        try:
          stat = path.stat()
        except OSError:
          continue
        if since is not None and stat.st_mtime < since:
          continue
        files.append({'path': path.relative_to(root).as_posix(), 'name': name, 'kind': kind,
                      'size': stat.st_size, 'modified': stat.st_mtime})
      if truncated:
        break
  # plots first, so a deck that prints one CSV per sample (HistorySet: histories_0..N.csv) cannot
  # push its plots past the cap; the count is reported so the GUI can say what was left out
  rank = {'image': 0, 'html': 1, 'pdf': 2, 'table': 3, 'text': 4}
  numbered = re.compile(r'_\d+\.[^./]+$')    # histories_17.csv: one of a per-sample series, kept last
  files.sort(key=lambda f: (bool(numbered.search(f['name'])), rank[f['kind']], -f['modified']))
  return {'folder': str(root) if root is not None else None, 'files': files[:MAX_OUTPUTS], 'total': len(files),
          'truncated': truncated}


def workingDirOf(xml, base):
  """
    The folder RAVEN writes a deck's outputs to: <RunInfo><WorkingDir>, relative to the deck's folder.
    @ In, xml, str, the deck
    @ In, base, Path, the folder the deck runs from
    @ Out, folder, Path, the working directory (base itself when the deck names none)
  """
  try:
    node = ET.fromstring(xml).find('RunInfo/WorkingDir')
  except ET.ParseError:
    node = None
  text = (node.text or '').strip() if node is not None else ''
  return (base / text).resolve() if text else base.resolve()
RUNS = Path(os.environ.get('RAVEN_STUDIO_RUNS', ROOT / 'webui_runs'))


class Run:
  """ One RAVEN run started from the GUI. """
  def __init__(self, runId, name, deckPath, logPath, ignoreVersions=False, interfaceCheck=False):
    """
      @ In, runId, str, unique id
      @ In, name, str, label shown in the GUI
      @ In, deckPath, Path, the input file RAVEN reads
      @ In, logPath, Path, combined stdout/stderr
      @ In, ignoreVersions, bool, optional, skip RAVEN's library version check (RAVEN_IGNORE_VERSIONS)
      @ In, interfaceCheck, bool, optional, run RAVEN in interfaceCheck mode (codes are not executed)
      @ Out, None
    """
    self.ignoreVersions = ignoreVersions
    self.interfaceCheck = interfaceCheck
    self.id = runId
    self.name = name
    self.deckPath = deckPath
    self.logPath = logPath
    self.status = 'queued'
    self.returncode = None
    self.started = time.time()
    self.finished = None
    self.process = None
    self.workingDir = None    # where RAVEN writes this run's outputs (set when started)

  def summary(self):
    """
      @ In, None
      @ Out, dict, JSON-ready status
    """
    end = self.finished or time.time()
    return {'id': self.id, 'name': self.name, 'status': self.status, 'returncode': self.returncode,
            'started': self.started, 'elapsed': round(end - self.started, 1), 'deck': str(self.deckPath),
            'ignoreVersions': self.ignoreVersions, 'interfaceCheck': self.interfaceCheck}


class RunManager:
  """ Starts, tracks, and stops RAVEN runs. """
  def __init__(self):
    """
      @ In, None
      @ Out, None
    """
    self._runs = {}
    self._lock = threading.Lock()

  def start(self, xml, name='deck', deckDir=None, ignoreVersions=False, interfaceCheck=False):
    """
      Write the deck and start RAVEN on it.
      @ In, xml, str, the deck
      @ In, name, str, optional, label
      @ In, deckDir, str, optional, folder the deck's relative paths resolve against
      @ In, ignoreVersions, bool, optional, skip RAVEN's library version check (RAVEN_IGNORE_VERSIONS=1)
      @ In, interfaceCheck, bool, optional, pass RAVEN's interfaceCheck flag: every code interface writes its
        inputs, but the external codes are replaced by a no-op, so the run is fast and makes no code outputs
      @ Out, run, Run, the started run
    """
    runId = uuid.uuid4().hex[:10]
    folder = RUNS / runId
    folder.mkdir(parents=True, exist_ok=True)
    base = Path(deckDir).resolve() if deckDir and Path(deckDir).is_dir() else folder
    deckPath = base / f'.studio_{runId}.xml'
    deckPath.write_text(xml, encoding='utf-8')
    (folder / 'deck.xml').write_text(xml, encoding='utf-8')   # kept for the results view
    run = Run(runId, name, deckPath, folder / 'run.log', ignoreVersions, interfaceCheck)
    run.workingDir = workingDirOf(xml, base)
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
    command = [*launcher.split(), str(run.deckPath)] + (['interfaceCheck'] if run.interfaceCheck else [])  # RAVEN's own flag (Driver.py)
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

  def outputs(self, runId):
    """
      Files a run wrote into its working directory (plots, printed CSVs, ...), newest first. Only files
      changed since the run started count, so outputs left by earlier runs of the same deck do not show.
      @ In, runId, str, run id
      @ Out, outputs, dict, {'folder', 'files': [{'path', 'name', 'kind', 'size', 'modified'}], 'total'} or None
    """
    run = self._runs.get(runId)
    if run is None:
      return None
    return listOutputs(run.workingDir, since=run.started - 1)

  def outputFile(self, runId, relPath):
    """
      One output file of a run, refusing anything outside its working directory.
      @ In, runId, str, run id
      @ In, relPath, str, path relative to the working directory
      @ Out, path, Path or None, the file when it exists inside the working directory
    """
    run = self._runs.get(runId)
    if run is None or run.workingDir is None:
      return None
    return fileInside(run.workingDir, relPath)


if sys.platform == 'win32':   # pragma: no cover - RAVEN's launcher is a bash script
  RunManager.stop = lambda self, runId: False

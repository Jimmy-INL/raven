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
  Is the Python environment RAVEN will run in able to run this RAVEN? Checked before a run, so a
  library mismatch shows up next to the Run button instead of as a failed run.

  The check uses RAVEN's own tools, so it cannot disagree with a real run:
    1. scripts/establish_conda_env.sh picks and activates the environment exactly as the
       raven_framework launcher does ($RAVEN_LIBS_NAME, then .ravenrc, else raven_libraries);
    2. scripts/library_handler.checkLibraries() compares that environment with dependencies.xml.
  Whether the shell that started the GUI has the environment activated does not matter: the
  launcher activates it itself on every run.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = r'''
cd "$1" || exit 2
source scripts/establish_conda_env.sh --quiet >/dev/null 2>&1
"${PYTHON_COMMAND:-python}" - <<'EOF'
import json, os, sys
sys.path.insert(0, 'scripts')
try:
  import library_handler as lh
  missing, wrong = lh.checkLibraries()
  error = None
except Exception as err:   # the env cannot even import RAVEN's checker
  missing, wrong, error = [], [], f'{type(err).__name__}: {err}'
print(json.dumps({'python': sys.executable, 'version': sys.version.split()[0],
                  'env': os.environ.get('CONDA_DEFAULT_ENV') or '', 'missing': missing, 'wrong': wrong, 'error': error}))
EOF
'''
_cache = {'result': None, 'at': 0.0, 'stamp': None}
_lock = threading.Lock()


def _stamp():
  """
    Changes when anything that decides the environment changes: dependencies.xml, .ravenrc, the
    RAVEN_LIBS_NAME variable.
    @ In, None
    @ Out, stamp, tuple, file times and the variable
  """
  files = [ROOT / 'dependencies.xml', ROOT / '.ravenrc', Path.home() / '.raven' / 'default_ravenrc']
  return tuple(f.stat().st_mtime if f.exists() else 0 for f in files) + (os.environ.get('RAVEN_LIBS_NAME', ''),)


def _run():
  """
    Run the check in a clean shell (only HOME, PATH and RAVEN_LIBS_NAME), like a fresh terminal.
    @ In, None
    @ Out, result, dict, see check()
  """
  env = {k: os.environ[k] for k in ('HOME', 'PATH', 'RAVEN_LIBS_NAME', 'USER', 'SHELL') if k in os.environ}
  # conda itself must be findable even when the GUI was started from an activated env
  for var in ('CONDA_EXE', 'CONDA_PYTHON_EXE', 'MAMBA_EXE'):
    if var in os.environ:
      env[var] = os.environ[var]
  started = time.time()
  try:
    proc = subprocess.run(['bash', '-c', _SCRIPT, 'envcheck', str(ROOT)], capture_output=True, text=True, env=env, timeout=120)
  except (OSError, subprocess.TimeoutExpired) as err:
    return {'ok': False, 'state': 'error', 'error': f'could not run the check: {err}', 'missing': [], 'wrong': []}
  line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith('{')), None)
  if line is None:
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    return {'ok': False, 'state': 'error', 'error': 'no Python environment could be set up for RAVEN: ' + ' / '.join(tail),
            'missing': [], 'wrong': []}
  data = json.loads(line)
  missing = [{'lib': m[0], 'need': m[1]} for m in data['missing']]
  wrong = [{'lib': w[0], 'need': w[1], 'found': w[2]} for w in data['wrong']]
  if data['error']:
    state = 'error'
  elif missing:
    state = 'missing'
  elif wrong:
    state = 'outdated'
  else:
    state = 'ok'
  return {'ok': state == 'ok', 'state': state, 'env': data['env'], 'python': data['python'], 'pythonVersion': data['version'],
          'missing': missing, 'wrong': wrong, 'error': data['error'], 'seconds': round(time.time() - started, 2),
          'fix': 'scripts/establish_conda_env.sh --install', 'fixCommand': f'cd "{ROOT}" && scripts/establish_conda_env.sh --install',
          'ignoreVersionsVar': 'RAVEN_IGNORE_VERSIONS=1'}


def check(refresh=False):
  """
    The environment check, cached until something that decides it changes.
    @ In, refresh, bool, optional, run it again regardless
    @ Out, result, dict, {'ok', 'state': ok|outdated|missing|error, 'env', 'python', 'pythonVersion',
          'missing': [{'lib', 'need'}], 'wrong': [{'lib', 'need', 'found'}], 'error', 'seconds', 'checkedAt', 'fix'}
  """
  with _lock:
    stamp = _stamp()
    if refresh or _cache['result'] is None or _cache['stamp'] != stamp:
      _cache['result'] = _run()
      _cache['at'] = time.time()
      _cache['stamp'] = stamp
    return {**_cache['result'], 'checkedAt': _cache['at']}


def warmUp():
  """
    Start the first check in the background when the server starts, so Run never waits for it.
    @ In, None
    @ Out, None
  """
  threading.Thread(target=check, daemon=True).start()

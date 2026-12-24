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
  Tests for the Studio launch modes: which address the server binds, and what it prints.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from webui.backend.launch import resolveBind, startupLines

SSH = {'SSH_CONNECTION': '10.0.0.5 51000 10.0.0.9 22'}


@pytest.mark.parametrize('mode, host, env, expected', [
  (None, None, {}, {'mode': 'local', 'host': '127.0.0.1'}),
  ('auto', None, {}, {'mode': 'local', 'host': '127.0.0.1'}),
  (None, None, SSH, {'mode': 'local', 'host': '127.0.0.1'}),
  ('local', None, {}, {'mode': 'local', 'host': '127.0.0.1'}),
  ('private', None, {}, {'mode': 'private', 'host': '0.0.0.0'}),
  ('public', None, {}, {'mode': 'public', 'host': '0.0.0.0'}),
  # the environment sets the mode when --mode is not given, and --mode wins over it
  (None, None, {'RAVEN_STUDIO_MODE': 'Private '}, {'mode': 'private', 'host': '0.0.0.0'}),
  ('local', None, {'RAVEN_STUDIO_MODE': 'public'}, {'mode': 'local', 'host': '127.0.0.1'}),
  # an explicit --host wins over any mode
  ('public', '127.0.0.1', {}, {'mode': 'custom', 'host': '127.0.0.1'}),
  (None, '192.168.1.4', {'RAVEN_STUDIO_MODE': 'local'}, {'mode': 'custom', 'host': '192.168.1.4'}),
])
def testResolveBind(mode, host, env, expected):
  assert resolveBind(mode, host, env) == expected


def testResolveBindRejectsUnknownEnvMode():
  with pytest.raises(ValueError, match='RAVEN_STUDIO_MODE'):
    resolveBind(None, None, {'RAVEN_STUDIO_MODE': 'open'})


def testLocalStartupIsOneLine():
  lines = startupLines({'mode': 'local', 'host': '127.0.0.1'}, 8765, {}, 'box', 'me')
  assert lines == ['RAVEN Studio (local mode): http://127.0.0.1:8765  (listening on 127.0.0.1:8765)']


def testSshPrintsTunnel():
  lines = startupLines({'mode': 'local', 'host': '127.0.0.1'}, 8770, {'SSH_CLIENT': '10.0.0.5 51000 22'}, 'node1', 'me')
  assert len(lines) == 2 and 'ssh -L 8770:127.0.0.1:8770 me@node1' in lines[1]
  assert not any('WARNING' in line for line in lines)


@pytest.mark.parametrize('mode, host', [('private', '0.0.0.0'), ('public', '0.0.0.0'), ('custom', '10.1.2.3')])
def testOpenBindWarns(mode, host):
  lines = startupLines({'mode': mode, 'host': host}, 8765, {}, 'node1', 'me')
  url = 'http://node1:8765' if host == '0.0.0.0' else f'http://{host}:8765'
  assert url in lines[0]
  warning = [line for line in lines if line.startswith('WARNING')]
  assert len(warning) == 1 and 'run code on this machine' in warning[0]
  assert ('authenticating proxy' in warning[0]) == (mode == 'public')


def testLoopbackNamesDoNotWarn():
  for host in ('localhost', '127.0.0.2', '::1'):
    assert not any('WARNING' in line for line in startupLines({'mode': 'custom', 'host': host}, 1, {}, 'h', 'u'))

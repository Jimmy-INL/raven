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
Where the Studio server listens, and what it tells the user at startup.

  - local: 127.0.0.1, reachable only from this machine (over SSH, through a tunnel).
  - private: 0.0.0.0, reachable from the network this machine is on.
  - public: 0.0.0.0, meant to sit behind an authenticating proxy.
  - auto (default): local, including over SSH.

The mode comes from --mode, else from RAVEN_STUDIO_MODE, else auto. An explicit --host wins over
the mode.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import ipaddress

MODES = ('auto', 'local', 'private', 'public')
MODE_ENV = 'RAVEN_STUDIO_MODE'
_HOSTS = {'local': '127.0.0.1', 'private': '0.0.0.0', 'public': '0.0.0.0'}


def resolveBind(mode, host, env):
  """
    Decide the launch mode and the address to bind.
    @ In, mode, str or None, --mode as given (None when not given)
    @ In, host, str or None, --host as given (None when not given)
    @ In, env, dict, environment variables
    @ Out, dict, {'mode': str, 'host': str}; mode is 'custom' when --host decides the address
  """
  if mode is None:
    mode = (env.get(MODE_ENV) or 'auto').strip().lower()
    if mode not in MODES:
      raise ValueError(f'{MODE_ENV}={env.get(MODE_ENV)!r} is not one of {", ".join(MODES)}')
  if mode == 'auto':
    mode = 'local'
  if host:
    return {'mode': 'custom', 'host': host}
  return {'mode': mode, 'host': _HOSTS[mode]}


def isLoopback(host):
  """
    @ In, host, str, bind address
    @ Out, bool, True when only this machine can reach it
  """
  if host == 'localhost':
    return True
  try:
    return ipaddress.ip_address(host).is_loopback
  except ValueError:
    return False


def overSsh(env):
  """
    @ In, env, dict, environment variables
    @ Out, bool, True when this session came in over SSH
  """
  return bool(env.get('SSH_CONNECTION') or env.get('SSH_CLIENT'))


def startupLines(bind, port, env, hostname, user):
  """
    What to print when the server starts: the URL, the tunnel command over SSH, and a warning
    when the port is open beyond this machine.
    @ In, bind, dict, resolveBind result
    @ In, port, int, port
    @ In, env, dict, environment variables
    @ In, hostname, str, this machine's name
    @ In, user, str, login name
    @ Out, list, lines to print
  """
  host = bind['host']
  loopback = isLoopback(host)
  shown = host if loopback or host not in ('0.0.0.0', '::') else hostname
  lines = [f'RAVEN Studio ({bind["mode"]} mode): http://{shown}:{port}  (listening on {host}:{port})']
  if overSsh(env):
    lines.append(f'Over SSH: on your own machine run  ssh -L {port}:127.0.0.1:{port} {user}@{hostname}'
                 f'  then open http://127.0.0.1:{port}')
  if not loopback:
    lines.append('WARNING: Studio runs RAVEN decks and Python models, so anyone who can reach this port can '
                 'run code on this machine as you.' +
                 (' Public mode must sit behind an authenticating proxy.' if bind['mode'] == 'public' else
                  ' Use --mode local (the default) unless the network is trusted.'))
  return lines

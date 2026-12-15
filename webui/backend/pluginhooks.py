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
Studio extensions shipped by RAVEN plugins.

A plugin may ship a `studio.py` (in its root or its `src/` folder) that teaches Studio about its
own outputs and inputs. Studio loads that one file by path, so the plugin package itself is never
imported and a plugin that does not ship one is unaffected. Studio knows nothing about any plugin
beyond what its `studio.py` says, and nothing is shown for a plugin that is not installed.

A `studio.py` sets `STUDIO_API = 1` and may define any of:
  - dashboardCategories() -> [{'key', 'name', 'hue'}]: extra dashboard slots, shown first;
    hue is one of HUES.
  - classifyPlot(name, kind, settings, animated) -> dict or None: slot and labels of a figure that
    a deck's <Plot> wrote ('cat', 'label', optional 'quantity', 'cycle', 'view', 'note').
  - classifyFile(name, animated) -> str or None: slot of a figure no deck claims, from its name.
  - exploreInput(name, text) -> dict or None: an input explorer for the plugin's own input files
    (None for files that are not the plugin's). It returns {title, subtitle, summary, views, issues,
    spans}; spans maps each drawn part's id to the characters of the input that define it,
    [[line, firstChar, endChar], ...] with 1-based lines, so Studio links drawing and text both ways.
    Views are 'grid' (a map of cells in layers) or 'stack' (columns of axial zones to scale).
A hook that raises is skipped (and reported once), so a broken plugin cannot break the dashboard.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import importlib.util
import logging
from pathlib import Path

API = 1
HUES = ('amber', 'teal', 'indigo', 'magenta', 'violet', 'slate')
_log = logging.getLogger('raven-studio')


class PluginHooks:
  """
    The `studio.py` of one plugin.
  """
  def __init__(self, name, module):
    """
      @ In, name, str, plugin folder name
      @ In, module, module, its loaded studio.py
      @ Out, None
    """
    self.name = name
    self._module = module
    self._failed = set()

  def call(self, function, *args, default=None):
    """
      Call one of the plugin's hooks.
      @ In, function, str, hook name
      @ In, args, tuple, its arguments
      @ In, default, object, optional, returned when the hook is missing or fails
      @ Out, result, object, what the hook returned
    """
    hook = getattr(self._module, function, None)
    if hook is None or function in self._failed:
      return default
    try:
      return hook(*args)
    except Exception as error:  # a plugin bug must not take Studio down
      self._failed.add(function)
      _log.warning('plugin %s: %s failed (%s); ignoring it', self.name, function, error)
      return default


def load(pluginDirs):
  """
    The Studio hooks of the installed plugins, in plugin order.
    @ In, pluginDirs, list, plugin folders
    @ Out, hooks, list, PluginHooks
  """
  hooks = []
  for folder in pluginDirs:
    folder = Path(folder)
    path = next((p for p in (folder / 'studio.py', folder / 'src' / 'studio.py') if p.is_file()), None)
    if path is None:
      continue
    try:
      spec = importlib.util.spec_from_file_location(f'ravenStudioHooks_{len(hooks)}', path)
      module = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(module)
    except Exception as error:
      _log.warning('plugin %s: could not load %s (%s)', folder.name, path, error)
      continue
    if getattr(module, 'STUDIO_API', None) != API:
      _log.warning('plugin %s: %s targets Studio API %s, this Studio has %s; ignoring it',
                   folder.name, path, getattr(module, 'STUDIO_API', None), API)
      continue
    hooks.append(PluginHooks(folder.name, module))
  return hooks


def explore(hooks, name, text):
  """
    The first installed plugin's explorer for a file.
    @ In, hooks, list, PluginHooks
    @ In, name, str, file name
    @ In, text, str, file contents
    @ Out, result, dict or None, the explorer plus 'plugin' (which plugin drew it)
  """
  for hook in hooks:
    result = hook.call('exploreInput', name, text)
    if isinstance(result, dict) and result.get('views') is not None:
      return {**result, 'plugin': hook.name}
  return None

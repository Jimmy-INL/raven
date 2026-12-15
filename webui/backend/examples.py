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
  Example decks the GUI can open: RAVEN's user-guide inputs, each with the folder it runs from so
  relative paths (models, files, includes) keep working.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / 'tests' / 'framework' / 'user_guide'
# readable titles for the user-guide sections
SECTIONS = {
  'ravenTutorial': 'Tutorial',
  'ForwardSamplingStrategies': 'Forward sampling',
  'AdaptiveSamplingStrategies': 'Adaptive sampling',
  'ReducedOrderModeling': 'Reduced-order models',
  'StatisticalAnalysis': 'Statistics',
  'DataMining': 'Data mining',
  'optimizing': 'Optimization',
  'EnsembleModel': 'Ensemble models',
}
_BOILERPLATE = ('This test is an example for the user guide to draw from.', 'Provides a user case of')


def _describe(path):
  """
    Title and one-line description of a deck from its TestInfo.
    @ In, path, Path, the deck
    @ Out, info, dict or None, None if the file is not a Simulation deck
  """
  try:
    root = ET.parse(path).getroot()
  except ET.ParseError:
    return None
  if root.tag != 'Simulation':
    return None
  node = root.find('TestInfo/description')
  text = ' '.join((node.text or '').split()) if node is not None else ''
  for lead in _BOILERPLATE:
    text = text.replace(lead, '').strip()
  if text.startswith('It '):
    text = 'This deck ' + text[3:]
  text = text[:1].upper() + text[1:]
  blocks = [b.tag for b in root if isinstance(b.tag, str) and b.tag not in ('RunInfo', 'TestInfo')]
  entities = sum(1 for b in root if b.tag not in ('RunInfo', 'TestInfo') for e in b if isinstance(e.tag, str))
  return {'description': text, 'blocks': blocks, 'entities': entities}


def _sources():
  """
    Folders example decks come from: RAVEN's user guide, plus examples and tests of every
    installed plugin (plugins/plugin_directory.xml) that has them.
    @ In, None
    @ Out, sources, list, [(prefix, root folder, glob patterns, section namer)]
  """
  out = [('guide', GUIDE, ['*/*.xml'], lambda p: SECTIONS.get(p.parent.name, p.parent.name))]
  directory = ROOT / 'plugins' / 'plugin_directory.xml'
  try:
    plugins = ET.parse(directory).getroot().findall('plugin')
  except (ET.ParseError, OSError):
    plugins = []
  for plugin in plugins:
    name = (plugin.findtext('name') or '').strip()
    location = Path((plugin.findtext('location') or '').strip())
    if not name or not location.is_dir():
      continue
    out.append((name, location, ['examples/**/*.xml', 'tests/**/*.xml'],
                lambda p, n=name, loc=location: f'{n} {p.relative_to(loc).parts[0]}: {p.parent.name}'))
  return out


def catalog():
  """
    @ In, None
    @ Out, list, [{'id', 'title', 'section', 'description', 'blocks', 'entities'}]
  """
  out = []
  for prefix, root, patterns, section in _sources():
    seen = set()
    for pattern in patterns:
      for path in sorted(root.glob(pattern)):
        if path in seen or 'gold' in path.parts or path.name.startswith('.'):
          continue
        seen.add(path)
        info = _describe(path)
        if info is None:
          continue
        title = path.stem.replace('_', ' ')
        title = ''.join((' ' + c if c.isupper() and i and not title[i - 1].isupper() else c) for i, c in enumerate(title))
        out.append({'id': f'{prefix}/{path.relative_to(root)}', 'title': title.strip().capitalize(),
                    'section': section(path), **info})
  return out


def load(exampleId):
  """
    @ In, exampleId, str, id from catalog() ("<source>/<path>")
    @ Out, deck, dict or None, {'xml', 'dir', 'name'}
  """
  prefix, _, rest = exampleId.partition('/')
  root = next((r for p, r, _, _ in _sources() if p == prefix), None)
  if root is None:
    return None
  path = (root / rest).resolve()
  if root.resolve() not in path.parents or not path.is_file():
    return None
  return {'xml': path.read_text(encoding='utf-8'), 'dir': str(path.parent), 'name': path.name}


_RELATIVE = re.compile(r'(ModuleToLoad="(?!/)[^"]+"|<Input[^>]*type="[^"]*"[^>]*>(?!/)[^<]+</Input>|<ExternalXML[^>]*node=|\.\./)')


def needsFolder(xml):
  """
    Whether a deck refers to files by relative path (models, input files, includes), so it only
    runs from its own folder.
    @ In, xml, str, the deck
    @ Out, needs, bool, True when it has relative references
  """
  return bool(_RELATIVE.search(xml))


def locate(name, xml, limit=5):
  """
    Where a deck opened from a file lives: files with the same name and the same content in the
    RAVEN checkout and installed plugins (the browser never says where a picked file came from).
    @ In, name, str, file name
    @ In, xml, str, its content
    @ In, limit, int, optional, max matches
    @ Out, matches, list, folders holding an identical copy, most specific first
  """
  want = xml.strip()
  roots = [ROOT / 'tests', ROOT / 'doc'] + [r for p, r, _, _ in _sources() if p != 'guide']
  found = []
  for root in roots:
    if not root.is_dir():
      continue
    for path in root.rglob(name):
      if len(found) >= limit:
        return found
      try:
        if path.is_file() and path.read_text(encoding='utf-8').strip() == want:
          found.append(str(path.parent))
      except (OSError, UnicodeDecodeError):
        continue
  return found


def pluginRoots():
  """
    Folders of the installed plugins (plugins/plugin_directory.xml).
    @ In, None
    @ Out, roots, list, plugin folders
  """
  return [str(r) for p, r, _, _ in _sources() if p != 'guide']

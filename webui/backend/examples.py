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


def catalog():
  """
    @ In, None
    @ Out, list, [{'id', 'title', 'section', 'description', 'blocks', 'entities'}]
  """
  out = []
  for path in sorted(GUIDE.glob('*/*.xml')):
    info = _describe(path)
    if info is None:
      continue
    section = SECTIONS.get(path.parent.name, path.parent.name)
    title = path.stem.replace('_', ' ')
    title = ''.join((' ' + c if c.isupper() and i and not title[i - 1].isupper() else c) for i, c in enumerate(title))
    out.append({'id': str(path.relative_to(GUIDE)), 'title': title.strip().capitalize(), 'section': section, **info})
  return out


def load(exampleId):
  """
    @ In, exampleId, str, id from catalog()
    @ Out, deck, dict or None, {'xml', 'dir', 'name'}
  """
  path = (GUIDE / exampleId).resolve()
  if GUIDE.resolve() not in path.parents or not path.is_file():
    return None
  return {'xml': path.read_text(encoding='utf-8'), 'dir': str(path.parent), 'name': path.name}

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
  Real-deck snippets for RAVEN Studio's palette: filled-in entity blocks cut from RAVEN's own decks.

  The decks are the ones the companion graph mines (companions.defaultSources: the user-guide decks
  first, labelled 'guide', then tests/framework; gold and ErrorChecks folders skipped, decks whose rook
  test expects a failure skipped, ExternalXML expanded, nothing under plugins/), read with the same
  helpers.

  For each entity kind (block, type, subType) the snippets are ranked:
    1. user-guide decks before test decks;
    2. typical before exotic: 'complete' is the share of the kind's common settings the block uses
       (a setting is a tag path such as samplerInit/limit; common = used by at least half the blocks of
       that kind), in quarter steps, higher first; then fewer rare settings (used by under a fifth);
    3. shorter (fewer XML elements) first, then the deck path.
  Near-identical blocks (the same set of tag paths and root attributes, whatever the values and the
  name) are kept once, the best ranked. Up to LIMIT per kind; blocks over MAX_ELEMENTS are skipped.

  The index is cached as JSON beside the companion index (snippets.json) and rebuilt when the same
  kind of fingerprint (XML file count and latest mtime of the mined folders) changes.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import json
import re
from copy import deepcopy
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from . import companions
from .examples import _BOILERPLATE

VERSION = 2          # bump when the index layout or the ranking rules change
LIMIT = 8            # snippets kept per kind
MAX_ELEMENTS = 150   # a block larger than this is not a snippet
MAX_USES = 20        # entities "Insert with what it uses" may bring along
COMMON = 0.5         # a setting used by at least this share of a kind's blocks is common
RARE = 0.2           # ... and by less than this share, rare (counted only for kinds with 5+ blocks)
CHECK_EVERY = 30.0   # seconds between fingerprint checks of the in-memory index

_INDEX = {'data': None, 'checked': 0.0}
_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z(])')
_LATEX = re.compile(r'\\[A-Za-z]+\{([^{}]*)\}')   # \texttt{x} -> x


###########
# DECKS   #
###########
def describe(root, path):
  """
    One line about a deck: the first sentence of its TestInfo description, else its file name.
    @ In, root, ET.Element, the <Simulation> node
    @ In, path, Path, the deck
    @ Out, text, str, the description
  """
  node = root.find('TestInfo/description')
  text = ' '.join((node.text or '').split()) if node is not None else ''
  for lead in _BOILERPLATE:
    text = text.replace(lead, '').strip()
  text = _LATEX.sub(r'\1', text)
  text = _SENTENCE.split(text, 1)[0].strip() if text else ''
  if text.startswith('It '):
    text = 'This deck ' + text[3:]
  if len(text) > 160:
    text = text[:157].rsplit(' ', 1)[0] + '...'
  return (text[:1].upper() + text[1:]) if text else Path(path).name


def settingsOf(node):
  """
    The settings a block uses: its root attributes (except name) and the tag paths below it.
    @ In, node, ET.Element, the entity element
    @ Out, settings, set, e.g. {'@subType', 'samplerInit', 'samplerInit/limit', 'variable/distribution'}
  """
  out = {f'@{a}' for a in node.attrib if a != 'name'}

  def walk(elem, prefix):
    for child in elem:
      if isinstance(child.tag, str):
        path = f'{prefix}{child.tag}'
        out.add(path)
        walk(child, path + '/')

  walk(node, '')
  return out


def _xmlOf(node):
  """
    @ In, node, ET.Element, the entity element (not modified)
    @ Out, xml, str, the element alone, indented two spaces, comments and tails dropped
  """
  copy = deepcopy(node)
  copy.tail = None
  for elem in copy.iter():
    if elem.text is not None and not elem.text.strip():
      elem.text = None
    elem.tail = None
  ET.indent(copy, space='  ')
  return ET.tostring(copy, encoding='unicode')


def _refItem(role, target):
  """
    @ In, role, str, the referencing tag
    @ In, target, dict, an entity or a stub from companions.refsOf
    @ Out, item, dict, {'role', 'name', 'block', 'type', 'subType'}
  """
  return {'role': role, 'name': target.get('name', ''), 'block': target['block'], 'type': target['type'],
          'subType': target.get('subType') or None}


def _candidates(entities, refs, deck, label, description):
  """
    The candidate snippets of one deck.
    @ In, entities, list, from companions.entitiesOf
    @ In, refs, list, from companions.refsOf
    @ In, deck, str, repo-relative deck path
    @ In, label, str, 'guide' or 'test'
    @ In, description, str, the deck's one-line description
    @ Out, out, list, [{'block', 'type', 'subType', 'name', 'xml', 'deck', 'label', 'description', 'refs', 'settings', 'size'}]
  """
  byEntity = {}
  for src, role, dst in refs:
    items = byEntity.setdefault(id(src), [])
    item = _refItem(role, dst)
    if item not in items:
      items.append(item)
  out = []
  for ent in entities:
    size = sum(1 for _ in ent['node'].iter())
    if size > MAX_ELEMENTS:
      continue
    out.append({'block': ent['block'], 'type': ent['type'], 'subType': ent['subType'], 'name': ent['name'],
                'xml': _xmlOf(ent['node']), 'deck': deck, 'label': label, 'description': description,
                'refs': byEntity.get(id(ent), []), 'settings': settingsOf(ent['node']), 'size': size})
  return out


###########
# RANKING #
###########
def rank(candidates, limit=LIMIT):
  """
    Orders the blocks of one kind (see the module docstring) and keeps one of each near-identical group.
    @ In, candidates, list, candidate dicts of one kind (with 'settings', 'size', 'label', 'deck')
    @ In, limit, int, optional, how many to keep
    @ Out, ranked, list, the kept candidates, best first, each with 'complete' and 'rare' added
  """
  total = len(candidates)
  if not total:
    return []
  counts = {}
  for cand in candidates:
    for s in cand['settings']:
      counts[s] = counts.get(s, 0) + 1
  common = {s for s, n in counts.items() if n / total >= COMMON}
  scored = []
  for cand in candidates:
    complete = len(cand['settings'] & common) / len(common) if common else 1.0
    rare = sum(1 for s in cand['settings'] if counts[s] / total < RARE) if total >= 5 else 0
    scored.append((cand['label'] != 'guide', -round(complete * 4) / 4, rare, cand['size'], cand['deck'],
                   cand, complete, rare))
  scored.sort(key=lambda x: x[:5])
  kept, shapes = [], set()
  for *_, cand, complete, rare in scored:
    shape = (cand['subType'], frozenset(cand['settings']))
    if shape in shapes:
      continue
    shapes.add(shape)
    kept.append({**cand, 'complete': round(complete, 3), 'rare': rare})
    if len(kept) >= limit:
      break
  return kept


def buildIndex(sources=None, limit=LIMIT):
  """
    Mines the decks into the snippet index.
    @ In, sources, list, optional, [(label, folder)] (companions.defaultSources() when None); a file is
      mined once, under the first source that holds it
    @ In, limit, int, optional, snippets kept per kind
    @ Out, index, dict, JSON-serializable {'version', 'stats', 'snippets': [snippet], 'byKey': {key: [i]}}
  """
  start = time.perf_counter()
  sources = companions.defaultSources() if sources is None else sources
  pools = {}
  seen = set()
  stats = {'files': 0, 'decks': 0, 'blocks': 0}
  for label, folder in sources:
    for path in companions._walkXml(Path(folder)):
      real = path.resolve()
      if real in seen or (companions.ROOT in real.parents and real.relative_to(companions.ROOT).parts[0] == 'plugins'):
        continue   # mined once; installed plugins never feed the snippets
      seen.add(real)
      stats['files'] += 1
      root, status, _ = companions._parseDeck(path)
      if status != 'ok':
        continue
      stats['decks'] += 1
      entities = companions.entitiesOf(root)
      refs = companions.refsOf(entities)
      for cand in _candidates(entities, refs, companions._relPath(path), label, describe(root, path)):
        stats['blocks'] += 1
        pools.setdefault(companions.typeKey(cand['block'], cand['type']), []).append(cand)
        if cand['subType']:
          pools.setdefault(companions.fullKey(cand['block'], cand['type'], cand['subType']), []).append(cand)
  snippets, byKey, ids = [], {}, {}
  for key in sorted(pools):
    for cand in rank(pools[key], limit):
      ident = (cand['deck'], cand['block'], cand['name'], cand['xml'])
      if ident not in ids:
        ids[ident] = len(snippets)
        public = {k: v for k, v in cand.items() if k != 'settings'}
        public['id'] = len(snippets)
        snippets.append(public)
      byKey.setdefault(key, []).append(ids[ident])
  stats['kinds'] = len(byKey)
  stats['snippets'] = len(snippets)
  return {'version': VERSION, 'builtAt': time.time(), 'stats': stats, 'snippets': snippets, 'byKey': byKey,
          'buildSeconds': round(time.perf_counter() - start, 3)}


#############
# CACHE     #
#############
def cacheFile():
  """
    @ In, None
    @ Out, path, Path, where the default index is cached (beside the companion index)
  """
  return companions.cacheFile().parent / 'snippets.json'


def fingerprint():
  """
    @ In, None
    @ Out, stamp, str, the companion fingerprint of the mined folders (no templates), tagged with VERSION
  """
  return f's{VERSION}:' + companions.fingerprint(templateDir=None)


def getIndex(refresh=False):
  """
    The snippet index of this checkout: from memory, else from the cache when its fingerprint matches,
    else built (and cached).
    @ In, refresh, bool, optional, rebuild even when the fingerprint matches
    @ Out, index, dict, the index
  """
  now = time.time()
  current = _INDEX['data']
  if current is not None and not refresh and now - _INDEX['checked'] < CHECK_EVERY:
    return current
  stamp = fingerprint()
  _INDEX['checked'] = now
  if current is not None and not refresh and current.get('fingerprint') == stamp:
    return current
  path = cacheFile()
  if not refresh and path.is_file():
    try:
      cached = json.loads(path.read_text(encoding='utf-8'))
      if cached.get('fingerprint') == stamp and cached.get('version') == VERSION:
        _INDEX['data'] = cached
        return cached
    except (OSError, ValueError):
      pass
  built = buildIndex()
  built['fingerprint'] = stamp
  try:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(built), encoding='utf-8')
    tmp.replace(path)
  except OSError:
    pass   # a read-only home still gets snippets, just rebuilt per process
  _INDEX['data'] = built
  return built


#############
# QUERIES   #
#############
def _keyOf(block, type, subType=None):   # pylint: disable=redefined-builtin
  """
    @ In, block, str, entity block
    @ In, type, str, entity tag
    @ In, subType, str, optional, subType (none: every subType of the type)
    @ Out, key, str, the index key
  """
  sub = (subType or '').strip()
  return companions.fullKey(block, type, sub) if sub else companions.typeKey(block, type)


def usesOf(snippet, limit=MAX_USES):
  """
    The entities a snippet references in its source deck, and what those reference in turn, so
    "Insert with what it uses" can bring them along.
    @ In, snippet, dict, a snippet from the index
    @ In, limit, int, optional, at most this many entities
    @ Out, uses, list, [{'block', 'type', 'subType', 'name', 'xml'}] in the order they are reached
  """
  path = companions.ROOT / snippet['deck']
  if not path.is_file():
    path = Path(snippet['deck'])
  root, status, _ = companions._parseDeck(path) if path.is_file() else (None, 'notDeck', 0)
  if status != 'ok':
    return []
  entities = companions.entitiesOf(root)
  refs = companions.refsOf(entities)
  start = next((e for e in entities if e['block'] == snippet['block'] and e['name'] == snippet['name']
                and e['type'] == snippet['type']), None)
  if start is None:
    return []
  out, done, todo = [], {id(start)}, [start]
  while todo and len(out) < limit:
    ent = todo.pop(0)
    for src, _, dst in refs:
      if src is ent and 'node' in dst and id(dst) not in done and len(out) < limit:
        done.add(id(dst))
        todo.append(dst)
        out.append({'block': dst['block'], 'type': dst['type'], 'subType': dst['subType'], 'name': dst['name'],
                    'xml': _xmlOf(dst['node'])})
  return out


def snippetsFor(block, type, subType=None, index=None, withUses=False):   # pylint: disable=redefined-builtin
  """
    The ranked snippets of one entity kind.
    @ In, block, str, entity block (e.g. 'Samplers')
    @ In, type, str, entity tag (e.g. 'MonteCarlo')
    @ In, subType, str, optional, subType (none: every subType of the type, ranked together)
    @ In, index, dict, optional, an index from buildIndex (the cached index of this checkout when None)
    @ In, withUses, bool, optional, add each snippet's 'uses' (re-reads its source deck)
    @ Out, snippets, list, [{'id', 'block', 'type', 'subType', 'name', 'xml', 'deck', 'label', 'description',
      'refs', 'size', 'complete', 'rare'}], best first
  """
  idx = getIndex() if index is None else index
  out = [dict(idx['snippets'][i]) for i in idx['byKey'].get(_keyOf(block, type, subType), [])]
  if withUses:
    for snip in out:
      snip['uses'] = usesOf(snip)
  return out


def counts(index=None):
  """
    @ In, index, dict, optional, an index from buildIndex (the cached one when None)
    @ Out, counts, dict, {key: number of snippets}, keys as "Samplers|MonteCarlo|*" or "Models|ROM|MSR"
  """
  idx = getIndex() if index is None else index
  return {k: len(v) for k, v in idx['byKey'].items()}

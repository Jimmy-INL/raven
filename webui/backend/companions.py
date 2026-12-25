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
  Companion graph for RAVEN Studio: what usually goes with an entity, mined from RAVEN's own decks.

  Sources (all inside this checkout; installed plugins are never mined):
    - test decks: tests/framework/**/*.xml whose root is <Simulation> (gold folders and ErrorChecks
      decks skipped, and so are the decks whose rook test expects a failure: a RavenErrors test or
      expected_fail in the folder's `tests` spec); the user-guide decks (tests/framework/user_guide)
      are labelled 'guide';
    - workflow templates (ravenframework/InputTemplates/Workflows), built with placeholder answers, one
      build per value of each choice field. They are kept apart: they label suggestions and drive
      templateMatch, but never count toward the shares.

  An entity is keyed by block, type and subType ("Models|ROM|GaussPolynomialRom"); "Models|ROM|*" is the
  type-level key that covers every subType. Two kinds of links:
    - uses / usedBy: real references inside a deck, read the way Studio reads them (lib/graph.ts refsOf):
      typed references (<Sampler class="Samplers" type="MonteCarlo">mc</Sampler>), plain-name references
      (<distribution>, <source>, <function>, <Target>) and the "data|Output|var" names in Plot settings;
    - cooccurs: P(companion type in deck | anchor type in deck), with deck counts.
  Shares are deck-level: the fraction of the decks holding the anchor in which the link appears.

  The index is built once and cached as JSON under ~/.cache/raven-studio (or $XDG_CACHE_HOME), and
  rebuilt when the fingerprint of the mined folders (deck and spec file count and latest mtime) changes.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / 'tests' / 'framework'
GUIDE = TESTS / 'user_guide'
TEMPLATES = ROOT / 'ravenframework' / 'InputTemplates' / 'Workflows'
VERSION = 3   # bump when the index layout or the mining rules change (stale caches are then ignored)
CHECK_EVERY = 30.0   # seconds between fingerprint checks of the in-memory index
SKIP_DIRS = {'gold', 'ErrorChecks', '__pycache__'}

# same entity blocks and plain-name references as the canvas (webui/frontend/src/lib/graph.ts)
ENTITY_BLOCKS = ('Steps', 'Samplers', 'Optimizers', 'Models', 'Distributions', 'DataObjects',
                 'OutStreams', 'Functions', 'Metrics', 'Files', 'Databases')
NAME_REFS = {'distribution': ('Distributions',), 'source': ('DataObjects', 'Databases'),
             'function': ('Functions',), 'Target': ('Functions',), 'target': ('Functions',)}
PIPE_REF = re.compile(r'^\s*([A-Za-z_][\w.-]*)\|(Input|Output|input|output)\b')
# placeholder answers by field kind, to build each workflow template without a user
_NAMES = {'inputs': 'x1, x2', 'features': 'x1, x2'}
_PLACEHOLDERS = {
  'model': 'model.py',
  'data': 'data.csv',
  'text': 'y',
  'variables': [{'name': f'x{i}', 'distribution': 'Uniform', 'params': {'lowerBound': 0, 'upperBound': 1}} for i in (1, 2)],
  'bounds': [{'name': f'x{i}', 'lower': 0, 'upper': 1, 'initial': 0.5} for i in (1, 2)],
}

_INDEX = {'data': None, 'checked': 0.0, 'cacheFile': None}


###########
# KEYS    #
###########
def fullKey(block, etype, subType=None):
  """
    @ In, block, str, top-level block (e.g. 'Models')
    @ In, etype, str, entity tag (e.g. 'ROM')
    @ In, subType, str, optional, subType attribute ('' or None when it has none)
    @ Out, key, str, "Models|ROM|GaussPolynomialRom" ("Samplers|MonteCarlo|" without a subType)
  """
  return f'{block}|{etype}|{(subType or "").strip()}'


def typeKey(block, etype):
  """
    @ In, block, str, top-level block
    @ In, etype, str, entity tag
    @ Out, key, str, the type-level key covering every subType ("Models|ROM|*")
  """
  return f'{block}|{etype}|*'


def splitKey(key):
  """
    @ In, key, str, a full or type-level key
    @ Out, parts, dict, {'block', 'type', 'subType'} (subType None when absent or '*')
  """
  block, etype, sub = key.split('|', 2)
  return {'block': block, 'type': etype, 'subType': sub if sub and sub != '*' else None}


def _anchorKeys(entity):
  """
    Keys an entity answers to as an anchor: its type-level key, plus its full key when it has a subType.
    @ In, entity, dict, {'block', 'type', 'subType'}
    @ Out, keys, list, keys
  """
  keys = [typeKey(entity['block'], entity['type'])]
  if entity.get('subType'):
    keys.append(fullKey(entity['block'], entity['type'], entity['subType']))
  return keys


def _typeOf(key):
  """
    @ In, key, str, full key
    @ Out, key, str, its type-level key
  """
  block, etype, _ = key.split('|', 2)
  return typeKey(block, etype)


###########
# DECKS   #
###########
def _expandExternal(node, folder, depth=0):
  """
    Replaces <ExternalXML node="X" xmlToLoad="file"/> nodes with the file's root, as RAVEN does
    (xmlUtils.expandExternalXML), without raising.
    @ In, node, ET.Element, node whose subtree may hold ExternalXML nodes
    @ In, folder, Path, the deck folder (relative files resolve from it)
    @ In, depth, int, optional, recursion guard
    @ Out, unresolved, int, ExternalXML nodes that could not be loaded
  """
  unresolved = 0
  for i, child in enumerate(list(node)):
    if child.tag == 'ExternalXML':
      target = (child.attrib.get('xmlToLoad') or '').strip()
      want = (child.attrib.get('node') or '').strip()
      path = Path(os.path.expanduser(target))
      path = path if path.is_absolute() else folder / path
      loaded = None
      if depth < 5 and target and path.is_file():
        try:
          loaded = ET.parse(path).getroot()
        except (ET.ParseError, OSError):
          loaded = None
      if loaded is None or loaded.tag != want:
        unresolved += 1
        continue
      node[i] = loaded
      unresolved += _expandExternal(loaded, folder, depth + 1)   # nested files resolve from the deck folder, as in RAVEN
    elif len(child):
      unresolved += _expandExternal(child, folder, depth)
  return unresolved


def entitiesOf(root):
  """
    Named entities of a deck, as the canvas lists them.
    @ In, root, ET.Element, the <Simulation> node
    @ Out, entities, list, [{'block', 'type', 'subType', 'name', 'node'}]
  """
  out = []
  for block in root:
    if block.tag not in ENTITY_BLOCKS:
      continue
    for node in block:
      if isinstance(node.tag, str):
        out.append({'block': block.tag, 'type': node.tag, 'subType': (node.attrib.get('subType') or '').strip() or None,
                    'name': (node.attrib.get('name') or '').strip(), 'node': node})
  return out


def refsOf(entities):
  """
    References between the entities of a deck, read the way the canvas reads them (graph.ts refsOf).
    Typed references count even when their target is not in the deck (it may live in a file RAVEN
    loads); plain names count only when they resolve, since <source> can also be a file name.
    @ In, entities, list, from entitiesOf
    @ Out, refs, list, [(fromEntity, role, toEntity)] where toEntity may be a stub {'block', 'type', 'subType'}
  """
  byName = {}
  for ent in entities:
    byName.setdefault(ent['name'], []).append(ent)

  def resolve(name, block=None, etype=None):
    hits = byName.get(name, [])
    for hit in hits:
      if (not block or hit['block'] == block) and (not etype or hit['type'] == etype):
        return hit
    for hit in hits:
      if not block or hit['block'] == block:
        return hit
    return None

  refs = []
  for ent in entities:
    seen = set()

    def walk(node, ent=ent, seen=seen):
      for child in node:
        if not isinstance(child.tag, str):
          continue
        text = (child.text or '').strip()
        leaf = len(child) == 0
        if 'class' in child.attrib and 'type' in child.attrib and text and leaf:
          block, etype = child.attrib['class'].strip(), child.attrib['type'].strip()
          target = resolve(text, block, etype)
          if target is None and block in ENTITY_BLOCKS and etype:
            target = {'block': block, 'type': etype, 'subType': None, 'name': text}
          if target is not None:
            refs.append((ent, child.tag, target))
            seen.add(id(target))
        elif child.tag in NAME_REFS and text and leaf:
          target = next((t for t in (resolve(text, b) for b in NAME_REFS[child.tag]) if t is not None), None)
          if target is not None:
            refs.append((ent, child.tag, target))
            seen.add(id(target))
        if not leaf:
          walk(child)

    walk(ent['node'])
    if ent['block'] == 'OutStreams':
      for child in ent['node'].iter():
        match = PIPE_REF.match(child.text or '') if child is not ent['node'] and len(child) == 0 else None
        target = resolve(match.group(1), 'DataObjects') if match else None
        if target is not None and id(target) not in seen:
          seen.add(id(target))
          refs.append((ent, 'source', target))
  return refs


def _deckFacts(root):
  """
    What the index keeps from one deck.
    @ In, root, ET.Element, the expanded <Simulation> node
    @ Out, facts, dict, {'entities': [entity], 'refs': [(from, role, to)]}
  """
  entities = entitiesOf(root)
  return {'entities': entities, 'refs': refsOf(entities)}


def _parseDeck(path):
  """
    @ In, path, Path, an XML file
    @ Out, root, ET.Element or None, the expanded <Simulation> node (None if it is not a deck)
    @ Out, status, str, 'ok', 'notDeck' or 'parseError'
    @ Out, unresolved, int, ExternalXML nodes that could not be loaded
  """
  try:
    text = path.read_text(encoding='utf-8', errors='replace')
  except OSError:
    return None, 'parseError', 0
  if '<Simulation' not in text:
    return None, 'notDeck', 0
  try:
    root = ET.fromstring(text)
  except ET.ParseError:
    return None, 'parseError', 0
  if root.tag != 'Simulation':
    return None, 'notDeck', 0
  return root, 'ok', _expandExternal(root, path.parent)


def _specValue(text):
  """
    A truthy test-spec value, read the way rook reads it (Tester.run: bool of the raw string), except
    that an explicit 'false', 'no' or '0' is false.
    @ In, text, str or bool, the value
    @ Out, truthy, bool, True when it is set
  """
  if isinstance(text, bool):
    return text
  return str(text).strip().lower() not in ('', 'false', 'no', '0')


def readSpec(path):
  """
    The tests of a rook spec file (the `tests` file of a test folder), parsed with rook's getpot
    rules (rook/trees/TreeStructure.getpot_to_input_node): "[Tests]" holds "[./name] ... [../]" blocks
    of "key = value" lines; '#' starts a comment outside quotes; quotes around values are dropped.
    Nested blocks (the differs of a test) are skipped. Never raises.
    @ In, path, Path, the spec file
    @ Out, tests, list, [{'name': str, **keys}] for each test
  """
  try:
    lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
  except OSError:
    return []
  tests, depth, current = [], 0, None
  for raw in lines:
    line, inString = '', False
    for char in raw:
      if char == "'":
        inString = not inString
      if char == '#' and not inString:
        break
      line += char
    line = line.strip()
    if line.startswith('[./') and line.endswith(']'):
      depth += 1
      if depth == 1:
        current = {'name': line[3:-1]}
        tests.append(current)
    elif line == '[../]':
      depth = max(depth - 1, 0)
      if depth == 0:
        current = None
    elif '=' in line and depth == 1 and current is not None:
      key, value = line.split('=', 1)
      current.setdefault(key.strip(), value.strip().strip("'"))
  return tests


def expectsFailure(test):
  """
    Whether a rook test expects its deck to fail: a RavenErrors test (it passes when RAVEN raises
    'expect_err'), or any test with 'expected_fail' set (rook inverts its result).
    @ In, test, dict, a test from readSpec
    @ Out, fails, bool, True when the deck is meant to fail
  """
  return test.get('type') == 'RavenErrors' or 'expect_err' in test or _specValue(test.get('expected_fail', ''))


def _specInputs(path):
  """
    Decks the tests of one spec file run, split by whether the test expects a failure.
    @ In, path, Path, the spec file
    @ Out, failing, set, resolved deck Paths of the tests expecting a failure
    @ Out, passing, set, resolved deck Paths of the other tests
  """
  failing, passing = set(), set()
  for test in readSpec(path):
    for name in (test.get('input') or '').split():
      if name.endswith('.xml'):
        (failing if expectsFailure(test) else passing).add((path.parent / name).resolve())
  return failing, passing


def _keepDir(name):
  """
    @ In, name, str, a folder name
    @ Out, keep, bool, whether the deck walk enters it (not gold, ErrorChecks, hidden or plugins)
  """
  return name not in SKIP_DIRS and not name.startswith('.') and name != 'plugins'


def _scan(folder):
  """
    XML files and rook spec files under a folder, skipping gold, ErrorChecks, hidden folders and
    anything under plugins, and the decks that the specs mark as meant to fail. A deck drops out only
    when every test that runs it expects a failure; decks no spec names stay. Specs in the folders
    between the checkout root and the folder count too (a spec may name a deck in a subfolder).
    @ In, folder, Path, root folder
    @ Out, paths, list, sorted Paths of the decks kept
    @ Out, specs, list, sorted Paths of the spec files read
    @ Out, dropped, list, sorted Paths of the decks dropped as meant to fail
  """
  folder = Path(folder)
  if not folder.is_dir():
    return [], [], []
  files, specs = [], []
  real = folder.resolve()
  for parent in (p for p in real.parents if p == ROOT or ROOT in p.parents):
    if (parent / 'tests').is_file():
      specs.append(parent / 'tests')
  for here, dirs, names in os.walk(folder):
    dirs[:] = sorted(d for d in dirs if _keepDir(d))
    files.extend(Path(here) / f for f in names if f.endswith('.xml') and not f.startswith('.'))
    if 'tests' in names and (Path(here) / 'tests').is_file():
      specs.append(Path(here) / 'tests')
  failing, passing = set(), set()
  for spec in specs:
    bad, good = _specInputs(spec)
    failing |= bad
    passing |= good
  failing -= passing
  kept, dropped = [], []
  for path in sorted(files):
    (dropped if path.resolve() in failing else kept).append(path)
  return kept, sorted(specs), dropped


def _walkXml(folder):
  """
    XML files under a folder, skipping gold, ErrorChecks, hidden folders, anything under plugins and
    the decks RAVEN's test specs mark as meant to fail (see _scan).
    @ In, folder, Path, root folder
    @ Out, paths, list, sorted Paths
  """
  return _scan(folder)[0]


def defaultSources():
  """
    @ In, None
    @ Out, sources, list, [(label, root folder)] mined in this order (guide first, so examples prefer it)
  """
  return [('guide', GUIDE), ('test', TESTS)]


###############
# TEMPLATES   #
###############
def _templateDecks():
  """
    Every workflow template, built with placeholder answers: one deck for the defaults and one per
    other value of each choice field. Falls back to the skeleton XML when a build fails.
    @ In, None
    @ Out, templates, list, [{'id', 'title', 'variants': [{'prefill': dict, 'xml': str}]}]
  """
  try:
    from ravenframework.InputTemplates import Workflows
  except Exception:   # RAVEN not importable: read the skeletons as they are
    Workflows = None
  out = []
  if Workflows is None:
    for path in sorted(TEMPLATES.glob('*.xml')):
      try:
        out.append({'id': path.stem, 'title': path.stem, 'variants': [{'prefill': {}, 'xml': path.read_text(encoding='utf-8')}]})
      except OSError:
        continue
    return out
  for info in Workflows.catalog():
    base = {}
    for f in info['fields']:
      if f.get('required') and f.get('default') is None:
        base[f['name']] = _NAMES.get(f['name'], 'y') if f['kind'] == 'names' else _PLACEHOLDERS.get(f['kind'], 'x')
    tries = [{}]
    for f in info['fields']:
      if f['kind'] == 'choice':
        tries.extend({f['name']: c['value']} for c in f.get('choices', []) if c['value'] != f.get('default'))
    variants = []
    for prefill in tries:
      try:
        xml = Workflows.buildXML(info['id'], {**base, **prefill})
      except Exception:
        continue
      variants.append({'prefill': prefill, 'xml': xml})
    if not variants:
      cls = Workflows.get(info['id'])
      skeleton = TEMPLATES / (cls.skeleton or '')
      if cls.skeleton and skeleton.is_file():
        variants.append({'prefill': {}, 'xml': skeleton.read_text(encoding='utf-8')})
    if variants:
      out.append({'id': info['id'], 'title': info['title'], 'variants': variants})
  return out


#############
# BUILDING  #
#############
def fingerprint(sources=None, templateDir=TEMPLATES):
  """
    Cheap fingerprint of the mined folders: XML file count and latest mtime, plus the template folder.
    @ In, sources, list, optional, [(label, folder)] (defaultSources() when None)
    @ In, templateDir, Path or None, optional, workflow template folder
    @ Out, stamp, str, the fingerprint
  """
  sources = defaultSources() if sources is None else sources
  count, latest = 0, 0.0
  folders = {Path(f).resolve() for _, f in sources}
  folders = {f for f in folders if not any(o in f.parents for o in folders)}   # nested ones are walked once
  for folder in sorted(folders):
    kept, specs, _ = _scan(folder)
    for path in kept + specs:   # a spec that newly marks a deck as meant to fail changes the stamp
      try:
        latest = max(latest, path.stat().st_mtime)
        count += 1
      except OSError:
        continue
  if templateDir is not None and Path(templateDir).is_dir():
    for path in Path(templateDir).iterdir():
      if path.suffix in ('.py', '.xml'):
        count += 1
        latest = max(latest, path.stat().st_mtime)
  return f'v{VERSION}:{count}:{latest:.3f}'


def _relPath(path):
  """
    @ In, path, Path, a deck
    @ Out, rel, str, repo-relative when inside the checkout, else absolute
  """
  try:
    return path.resolve().relative_to(ROOT).as_posix()
  except ValueError:
    return path.as_posix()


class _Tally:
  """ Deck sets per link group, per companion key and per companion type, turned into counts and examples. """
  def __init__(self):
    """
      @ In, None
      @ Out, None
    """
    self.groups = {}

  def add(self, group, companion, deck):
    """
      @ In, group, tuple, link group key
      @ In, companion, str, companion full key
      @ In, deck, int, deck index
      @ Out, None
    """
    entry = self.groups.setdefault(group, [set(), {}, {}])
    entry[0].add(deck)
    entry[1].setdefault(companion, set()).add(deck)
    entry[2].setdefault(_typeOf(companion), set()).add(deck)   # a union: two subTypes in one deck count once

  def export(self):
    """
      @ In, None
      @ Out, rows, list, [group..., decks, examples, kinds, types] where kinds is [[fullKey, decks, examples]]
        and types is [[typeKey, decks, examples]], each sorted by deck count
    """
    rows = []
    order = lambda x: (-x[1], x[0])
    for group, (decks, comps, types) in self.groups.items():
      kinds = sorted(([c, len(d), sorted(d)[:3]] for c, d in comps.items()), key=order)
      perType = sorted(([t, len(d), sorted(d)[:3]] for t, d in types.items()), key=order)
      rows.append([*group, len(decks), sorted(decks)[:3], kinds, perType])
    return rows


def _templateFacts(templates):
  """
    Entity keys and references of every template variant.
    @ In, templates, list, from _templateDecks
    @ Out, out, list, [{'id', 'title', 'variants': [{'prefill', 'keys': [fullKey], 'refs': [[fromKey, role, toKey]]}]}]
  """
  out = []
  for tmpl in templates:
    variants = []
    for var in tmpl['variants']:
      try:
        root = ET.fromstring(var['xml'])
      except ET.ParseError:
        continue
      facts = _deckFacts(root)
      keys = sorted({fullKey(e['block'], e['type'], e['subType']) for e in facts['entities']})
      refs = sorted({(fullKey(a['block'], a['type'], a['subType']), role, fullKey(b['block'], b['type'], b.get('subType')))
                     for a, role, b in facts['refs']})
      variants.append({'prefill': var['prefill'], 'keys': keys, 'refs': [list(r) for r in refs]})
    if variants:
      out.append({'id': tmpl['id'], 'title': tmpl['title'], 'variants': variants})
  return out


def buildIndex(sources=None, templates=None):
  """
    Mines the decks into the companion index.
    @ In, sources, list, optional, [(label, folder)] (defaultSources() when None); a file is mined once,
      under the first source that holds it
    @ In, templates, list, optional, [{'id', 'title', 'variants': [{'prefill', 'xml'}]}] (the workflow
      templates when None; [] for none)
    @ Out, index, dict, JSON-serializable index
  """
  start = time.perf_counter()
  sources = defaultSources() if sources is None else sources
  decks, labels = [], []
  stats = {'files': 0, 'decks': 0, 'notDeck': 0, 'parseErrors': 0, 'externalUnresolved': 0, 'expectedFail': 0,
           'bySource': {}}
  types = {}
  uses, usedBy, cooccurs, siblings = _Tally(), _Tally(), _Tally(), _Tally()
  seen, dropped = set(), set()
  for label, folder in sources:
    kept, _, failing = _scan(Path(folder))
    dropped.update(p.resolve() for p in failing)
    stats['expectedFail'] = len(dropped)   # decks the test specs mark as meant to fail, never mined
    for path in kept:
      real = path.resolve()
      if real in seen or (ROOT in real.parents and real.relative_to(ROOT).parts[0] == 'plugins'):
        continue   # mined once; installed plugins never feed the index
      seen.add(real)
      stats['files'] += 1
      root, status, unresolved = _parseDeck(path)
      if status == 'parseError':
        stats['parseErrors'] += 1
        continue
      if status == 'notDeck':
        stats['notDeck'] += 1
        continue
      stats['externalUnresolved'] += unresolved
      deck = len(decks)
      decks.append(_relPath(path))
      labels.append(label)
      stats['decks'] += 1
      stats['bySource'][label] = stats['bySource'].get(label, 0) + 1
      facts = _deckFacts(root)
      fulls = {fullKey(e['block'], e['type'], e['subType']) for e in facts['entities']}
      anchors = {k for e in facts['entities'] for k in _anchorKeys(e)}
      for key in anchors:
        types.setdefault(key, set()).add(deck)
      for a in anchors:
        for f in fulls:
          if _typeOf(f) != _typeOf(a):
            cooccurs.add((a, _typeOf(f)), f, deck)
      steps = {}
      for src, role, dst in facts['refs']:
        dstFull = fullKey(dst['block'], dst['type'], dst.get('subType'))
        srcFull = fullKey(src['block'], src['type'], src['subType'])
        for a in _anchorKeys(src):
          uses.add((a, dst['block'], role), dstFull, deck)
        if 'node' in dst:   # a target missing from the deck has no decks to be counted against
          for a in _anchorKeys(dst):
            usedBy.add((a, src['block'], role), srcFull, deck)
        if src['block'] == 'Steps':
          steps.setdefault(id(src), (src['type'], []))[1].append((role, dst))
      # entities wired by the same Step: the PointSet a MultiRun writes for a MonteCarlo
      for stepType, members in steps.values():
        for roleA, entA in members:
          for roleB, entB in members:
            if entA is entB:
              continue
            for a in _anchorKeys(entA):
              siblings.add((a, _typeOf(fullKey(entB['block'], entB['type'], entB.get('subType')))),
                           f'{stepType}|{roleA}|{roleB}', deck)
  templates = _templateDecks() if templates is None else templates
  stats['templates'] = len(templates)
  index = {
    'version': VERSION,
    'builtAt': time.time(),
    'stats': stats,
    'decks': decks,
    'labels': labels,
    'types': {k: len(v) for k, v in types.items()},
    'uses': uses.export(),
    'usedBy': usedBy.export(),
    'cooccurs': cooccurs.export(),
    'siblings': siblings.export(),
    'templates': _templateFacts(templates),
  }
  index['buildSeconds'] = round(time.perf_counter() - start, 3)
  return index


#############
# CACHE     #
#############
def cacheFile():
  """
    @ In, None
    @ Out, path, Path, where the default index is cached ($RAVEN_STUDIO_CACHE, $XDG_CACHE_HOME or ~/.cache)
  """
  base = os.environ.get('RAVEN_STUDIO_CACHE') or os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'raven-studio')
  return Path(base) / 'companions.json'


def _prepare(index):
  """
    Lookup tables for queries (not stored).
    @ In, index, dict, from buildIndex or the cache
    @ Out, index, dict, the same dict with '_by' lookups added
  """
  by = {}
  for kind in ('uses', 'usedBy', 'cooccurs', 'siblings'):
    table = {}
    for row in index[kind]:
      table.setdefault(row[0], []).append(row)
    by[kind] = table
  index['_by'] = by
  return index


def getIndex(refresh=False):
  """
    The companion index of this checkout: from memory, else from the cache file when its fingerprint
    matches, else built (and cached).
    @ In, refresh, bool, optional, rebuild even when the fingerprint matches
    @ Out, index, dict, the index
  """
  now = time.time()
  current = _INDEX['data']
  if current is not None and not refresh and now - _INDEX['checked'] < CHECK_EVERY:
    return current
  stamp = fingerprint(templateDir=TEMPLATES)
  _INDEX['checked'] = now
  if current is not None and not refresh and current.get('fingerprint') == stamp:
    return current
  path = cacheFile()
  if not refresh and path.is_file():
    try:
      cached = json.loads(path.read_text(encoding='utf-8'))
      if cached.get('fingerprint') == stamp and cached.get('version') == VERSION:
        _INDEX['data'] = _prepare(cached)
        return _INDEX['data']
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
    pass   # a read-only home still gets suggestions, just rebuilt per process
  _INDEX['data'] = _prepare(built)
  return _INDEX['data']


#############
# QUERIES   #
#############
def parseEntities(text):
  """
    The deck entities a request sends, as JSON text.
    @ In, text, str or None, JSON list of {'block', 'type', 'subType'?} (or [block, type, subType?])
    @ Out, entities, list, [{'block', 'type', 'subType'}]
  """
  if not text:
    return []
  try:
    data = json.loads(text)
  except ValueError as err:
    raise ValueError(f'entities is not JSON: {err}') from err
  if not isinstance(data, list):
    raise ValueError('entities must be a JSON list')
  return _normEntities(data)


def _normEntities(deckEntities):
  """
    @ In, deckEntities, list or None, [{'block', 'type', 'subType'?}] or [[block, type, subType?]]
    @ Out, entities, list, [{'block', 'type', 'subType'}]
  """
  out = []
  for item in deckEntities or []:
    if isinstance(item, dict):
      block, etype, sub = item.get('block'), item.get('type'), item.get('subType')
    elif isinstance(item, (list, tuple)) and len(item) >= 2:
      block, etype, sub = item[0], item[1], item[2] if len(item) > 2 else None
    else:
      continue
    if block and etype:
      out.append({'block': str(block), 'type': str(etype), 'subType': str(sub).strip() or None if sub else None})
  return out


def _templatesWith(idx, test):
  """
    @ In, idx, dict, the index
    @ In, test, callable, test(variant) -> bool
    @ Out, ids, list, ids of the templates with a variant passing the test
  """
  return [t['id'] for t in idx['templates'] if any(test(v) for v in t['variants'])]


def _anchorMatch(key, anchor):
  """
    @ In, key, str, full key from a template
    @ In, anchor, str, anchor key (full or type-level)
    @ Out, match, bool, whether the template entity is that anchor
  """
  return key == anchor or (anchor.endswith('|*') and _typeOf(key) == anchor)


def suggest(block, type, subType=None, deckEntities=None, limit=8, index=None, includeSatisfied=False):   # pylint: disable=redefined-builtin
  """
    What usually goes with an entity, ranked by the share of mined decks holding the anchor that also
    hold the companion (or the link to it). Each suggestion names one type: 'decks' and 'share' count
    the anchor decks with that type (in that role, for links); 'roleDecks' and 'roleShare' count those
    with any type in the role (any distribution for a sampler's <distribution>), and rank the list.
    'subType' is set only when the type was seen with a single subType; otherwise it is None and the
    alternatives start with its subTypes, most common first, followed by the other types in the role.
    @ In, block, str, the anchor's block (e.g. 'Samplers')
    @ In, type, str, the anchor's tag (e.g. 'MonteCarlo')
    @ In, subType, str, optional, the anchor's subType; None covers every subType
    @ In, deckEntities, list, optional, entities already in the deck ({'block', 'type', 'subType'});
      a suggestion is dropped when one of them already has a type seen in that role
    @ In, limit, int, optional, max suggestions
    @ In, index, dict, optional, an index from buildIndex (the cached index of this checkout when None)
    @ In, includeSatisfied, bool, optional, keep the suggestions deckEntities already satisfy
    @ Out, suggestions, list, [{'block', 'type', 'subType', 'relation', 'port', 'share', 'decks', 'of',
          'roleShare', 'roleDecks', 'examples', 'alternatives', 'templates', 'via', 'lift'}]
  """
  idx = getIndex() if index is None else index
  idx = idx if '_by' in idx else _prepare(idx)
  anchor = fullKey(block, type, subType) if subType else typeKey(block, type)
  of = idx['types'].get(anchor, 0)
  if not of and subType:   # an unseen subType: fall back to the type
    anchor = typeKey(block, type)
    of = idx['types'].get(anchor, 0)
  if not of:
    return []
  total = max(len(idx['decks']), 1)
  have = {(e['block'], e['type']) for e in _normEntities(deckEntities)}
  by = idx['_by']
  examples = lambda ids: [idx['decks'][i] for i in ids]
  out, explained = [], {}

  def entry(relation, decks, kinds, types, port):
    # the head is the most common type; it names a subType only when that type was seen with one subType,
    # else it is type-level (subType None) and its subTypes lead the alternatives, most common first
    headType, headDecks, headIds = types[0]
    subs = [k for k in kinds if _typeOf(k[0]) == headType]
    concrete = len(subs) == 1
    head = splitKey(subs[0][0] if concrete else headType)
    alts = (subs[1:] if concrete else subs) + [k for k in kinds if _typeOf(k[0]) != headType]
    return {**head, 'relation': relation, 'port': port, 'share': round(headDecks / of, 4), 'decks': headDecks,
            'of': of, 'roleShare': round(decks / of, 4), 'roleDecks': decks, 'examples': examples(headIds),
            'alternatives': [{**splitKey(c), 'share': round(n / of, 4), 'decks': n} for c, n, _ in alts[:8]],
            'templates': [], 'via': None, 'lift': None}

  for relation in ('uses', 'usedBy'):
    for _, cBlock, role, decks, _ids, comps, types in by[relation].get(anchor, []):
      kinds = {(splitKey(c)['block'], splitKey(c)['type']) for c, _, _ in comps}
      for kind in kinds:
        explained[kind] = max(explained.get(kind, 0), decks / of)
      if have & kinds and not includeSatisfied:
        continue
      item = entry(relation, decks, comps, types, role)
      if relation == 'uses':
        item['templates'] = _templatesWith(idx, lambda v, r=role, b=cBlock: any(
          _anchorMatch(f, anchor) and rr == r and t.startswith(b + '|') for f, rr, t in v['refs']))
      else:
        item['templates'] = _templatesWith(idx, lambda v, r=role, b=cBlock: any(
          _anchorMatch(t, anchor) and rr == r and f.startswith(b + '|') for f, rr, t in v['refs']))
      out.append(item)
  via = {row[1]: row for row in by['siblings'].get(anchor, [])}
  for _, cType, decks, _ids, comps, types in by['cooccurs'].get(anchor, []):
    head = splitKey(cType)
    kind = (head['block'], head['type'])
    # a direct link that accounts for most of the co-occurrence already says it (MonteCarlo-Uniform);
    # a weak one in another role does not (a Restart PointSet next to the PointSet a MultiRun writes)
    if explained.get(kind, 0) >= 0.5 * decks / of or (kind in have and not includeSatisfied):
      continue
    item = entry('cooccurs', decks, comps, types, None)
    base = idx['types'].get(cType, 0) / total
    item['lift'] = round((decks / of) / base, 3) if base else None
    sib = via.get(cType)
    if sib is not None:
      step, anchorRole, role = sib[4][0][0].split('|')
      item['via'] = {'step': step, 'anchorRole': anchorRole, 'role': role, 'share': round(sib[4][0][1] / of, 4)}
      item['port'] = role
    item['templates'] = _templatesWith(idx, lambda v, c=cType: any(_anchorMatch(k, anchor) for k in v['keys'])
                                       and any(_typeOf(k) == c for k in v['keys']))
    out.append(item)
  out.sort(key=lambda s: (-s['roleShare'], -s['share'], s['relation'] == 'cooccurs', s['block'], s['type']))
  return out[:max(int(limit), 0)]


def _covers(entity, key):
  """
    Whether a template entity can stand for a deck entity: same block and type (any distribution
    stands for any other, since the form lets the user pick it) and no clashing subType.
    @ In, entity, dict, deck entity {'block', 'type', 'subType'}
    @ In, key, str, template entity full key
    @ Out, covers, bool, True when it does
  """
  other = splitKey(key)
  if other['block'] != entity['block']:
    return False
  if entity['block'] == 'Distributions':
    return True
  if other['type'] != entity['type']:
    return False
  return not entity['subType'] or not other['subType'] or entity['subType'] == other['subType']


def templateMatch(deckEntities, index=None):
  """
    Workflow templates the partial deck could grow into: every deck entity has a counterpart in one of
    the template's builds. Scored by how much of that build the deck already has.
    @ In, deckEntities, list, entities in the deck ({'block', 'type', 'subType'})
    @ In, index, dict, optional, an index from buildIndex (the cached index of this checkout when None)
    @ Out, matches, list, [{'id', 'title', 'score', 'matched', 'total', 'missing', 'prefill'}], best first
  """
  idx = index if index is not None else getIndex()
  entities = _normEntities(deckEntities)
  if not entities:
    return []
  out = []
  for tmpl in idx['templates']:
    best = None
    for var in tmpl['variants']:
      if not all(any(_covers(e, k) for k in var['keys']) for e in entities):
        continue
      have = [k for k in var['keys'] if any(_covers(e, k) for e in entities)]
      missing, seenKinds = [], set()
      for k in var['keys']:
        part = splitKey(k)
        kind = (part['block'], part['type'])
        if k not in have and kind not in seenKinds:
          seenKinds.add(kind)
          missing.append(part)
      score = round(len(have) / max(len(var['keys']), 1), 4)
      if best is None or score > best['score']:
        best = {'id': tmpl['id'], 'title': tmpl['title'], 'score': score, 'matched': len(have),
                'total': len(var['keys']), 'missing': missing, 'prefill': var['prefill']}
    if best is not None:
      out.append(best)
  out.sort(key=lambda m: (-m['score'], m['id']))
  return out


def summary(idx=None):
  """
    @ In, idx, dict, optional, index (the cached one when None)
    @ Out, stats, dict, mining stats, build time and fingerprint
  """
  idx = idx if idx is not None else getIndex()
  return {**idx['stats'], 'buildSeconds': idx.get('buildSeconds'), 'builtAt': idx.get('builtAt'),
          'fingerprint': idx.get('fingerprint')}

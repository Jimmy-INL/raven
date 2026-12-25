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
  RAVEN GUI backend (FastAPI). Serves the schema built from RAVEN's InputData specs, validates
  decks with the same specs, and serves the built frontend.

  Run: python -m webui.backend.app [--port 8765]   (from the RAVEN root, with RAVEN's environment)

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import functools
import os
from pathlib import Path

# RAVEN probes DISPLAY with a Tk window at import (utils.displayAvailable); the server draws
# nothing, and an unreachable display makes that probe block, so run headless.
os.environ.pop('DISPLAY', None)

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import companions as companionsModule
from . import envcheck
from . import csvdata as csvdataModule
from . import examples as examplesModule
from . import pluginhooks as pluginhooksModule
from . import palette as paletteModule
from . import runscan as runscanModule
from . import schema as schemaModule
from . import snippets as snippetsModule
from . import workflows as workflowsModule
from .docs import summary, toMarkdown
from .runs import RunManager, fileInside, listOutputs
from .validate import validateDeck

FRONTEND = Path(__file__).resolve().parents[1] / 'frontend' / 'dist'
app = FastAPI(title='RAVEN Studio', version='0.2')
RUNS = RunManager()


@functools.lru_cache(maxsize=1)
def _schema():
  """
    The schema, built once per process (RAVEN's specs do not change while it runs).
    @ In, None
    @ Out, schema, dict, see schema.buildSchema
  """
  schema = schemaModule.buildSchema()
  _render(schema)
  return schema


def _render(schema):
  """
    Turn every LaTeX description into Markdown plus a one-line summary, in place.
    @ In, schema, dict, see schema.buildSchema
    @ Out, None
  """
  def walk(node):
    node['description'] = toMarkdown(node.get('description', ''))
    node['summary'] = summary(node['description'])
    for attribute in node.get('attributes', []):
      attribute['description'] = toMarkdown(attribute.get('description', ''))
    for child in node.get('children', []):
      walk(child)
  for entry in schema['blocks'].values():
    entry['description'] = toMarkdown(entry.get('description', ''))
    if 'node' in entry:
      walk(entry['node'])
    for node in entry['entities'].values():
      walk(node)
  for subs in schema['subTypes'].values():
    for node in subs.values():
      walk(node)


class Deck(BaseModel):
  """ A deck sent for validation. """
  xml: str
  workingDir: str | None = None


class RunRequest(BaseModel):
  """ A deck to run. """
  xml: str
  name: str = 'deck'
  workingDir: str | None = None
  ignoreVersions: bool = False
  interfaceCheck: bool = False


@app.get('/api/schema/blocks')
def blocks():
  """
    Top-level blocks with their entity types (no node detail; small, for palettes and menus).
    @ In, None
    @ Out, dict, block -> {description, entities: [names], subTyped: {entity: [subTypes]}}
  """
  s = _schema()
  out = {}
  for block, entry in s['blocks'].items():
    # subTypes nobody writes in an input (bases, aliases, ROM collections) stay out (palette.py)
    hiddenSubs = {key: set(info['hidden']) for key, info in s.get('subGroups', {}).items()}
    subTyped = {entity.split('.', 1)[1]: sorted(sub for sub in subs if sub not in hiddenSubs.get(entity, ()))
                for entity, subs in s['subTypes'].items() if entity.split('.', 1)[0] == block}
    subGroups = {entity.split('.', 1)[1]: info['groups'] for entity, info in s.get('subGroups', {}).items()
                 if entity.split('.', 1)[0] == block}
    hidden = set(entry.get('hidden', []))
    names = [n for n in entry['entities'] if n not in hidden]
    if block == 'Models':
      order = {n: i for i, n in enumerate(paletteModule.MODEL_ORDER)}
      names.sort(key=lambda n: (order.get(n, len(order)), n))
    else:
      names.sort()
    summaries = _distinct({name: node.get('summary', '') for name, node in entry['entities'].items()})
    out[block] = {'description': entry['description'], 'entities': names, 'subTyped': subTyped, 'subGroups': subGroups,
                  'folderOrder': paletteModule.FOLDER_ORDER, 'manualOrder': block == 'Models',
                  'settings': bool(entry.get('settings')),
                  'summaries': summaries,
                  'subSummaries': {entity: _distinct({sub: s['subTypes'][f'{block}.{entity}'][sub].get('summary', '') for sub in subs})
                                   for entity, subs in subTyped.items()}}
  return out


def _distinct(summaries):
  """
    Drop summaries shared by several types: subclasses that inherit a parent's description (every
    Step reuses MultiRun's) would otherwise all show the same, misleading text.
    @ In, summaries, dict, type -> summary
    @ Out, summaries, dict, type -> summary ('' where it was not unique)
  """
  counts = {}
  for text in summaries.values():
    counts[text] = counts.get(text, 0) + 1
  return {name: (text if counts[text] == 1 else '') for name, text in summaries.items()}


@app.get('/api/schema/block/{block}')
def blockNode(block: str):
  """
    Spec of a block that holds settings rather than entities (RunInfo).
    @ In, block, str, block name
    @ Out, dict, node description
  """
  node = _schema()['blocks'].get(block, {}).get('node')
  if node is None:
    raise HTTPException(404, f'unknown block {block}')
  return node


@app.get('/api/schema/entity/{block}/{entity}')
def entity(block: str, entity: str, subType: str | None = None):
  """
    Full spec of one entity type, with its subType spec merged when one is given.
    @ In, block, str, block name (e.g. Samplers)
    @ In, entity, str, entity type (e.g. MonteCarlo)
    @ In, subType, str, optional, subType (e.g. a ROM or Plot type)
    @ Out, dict, node description
  """
  s = _schema()
  node = s['blocks'].get(block, {}).get('entities', {}).get(entity)
  if node is None:
    raise HTTPException(404, f'unknown entity {block}/{entity}')
  default = s.get('defaultSubTypes', {}).get(f'{block}.{entity}')
  if not subType:
    if not default:
      return node
    # RAVEN reads an entity without subType as its default interface: show that spec, and say so
    subType = default
  sub = s['subTypes'].get(f'{block}.{entity}', {}).get(subType)
  if sub is None:
    raise HTTPException(404, f'unknown subType {subType} for {block}/{entity}')
  merged = dict(node)
  names = {a['name'] for a in node['attributes']}
  merged['attributes'] = node['attributes'] + [a for a in sub['attributes'] if a['name'] not in names]
  childNames = {c['name'] for c in node['children']}
  merged['children'] = node['children'] + [c for c in sub['children'] if c['name'] not in childNames]
  merged['description'] = sub['description'] or node['description']
  merged['strict'] = node['strict'] and sub['strict']
  if default:
    # the subType field shows RAVEN's default ("default (GeneralPlot)") instead of an empty choice
    merged['attributes'] = [dict(a, default=a.get('default') or default) if a['name'] == 'subType' else a for a in merged['attributes']]
  return merged


@app.get('/api/schema/errors')
def schemaErrors():
  """
    Entities whose spec RAVEN cannot build (shown to the user instead of hidden).
    @ In, None
    @ Out, list, error records
  """
  return _schema()['errors']


@app.post('/api/deck/validate')
def validate(deck: Deck):
  """
    Validate a deck with RAVEN's own InputData specs (nothing is run).
    @ In, deck, Deck, the XML and optional working directory for <ExternalXML>
    @ Out, dict, {'ok', 'errors', 'entities'}
  """
  return validateDeck(deck.xml, deck.workingDir)


@app.get('/api/examples')
def exampleList():
  """
    @ In, None
    @ Out, list, example decks (RAVEN user guide)
  """
  return examplesModule.catalog()


@app.get('/api/examples/{exampleId:path}')
def exampleDeck(exampleId: str):
  """
    @ In, exampleId, str, example id
    @ Out, dict, {'xml', 'dir', 'name'}
  """
  deck = examplesModule.load(exampleId)
  if deck is None:
    raise HTTPException(404, f'unknown example {exampleId}')
  return deck


@app.get('/api/workflows')
def workflowList():
  """
    @ In, None
    @ Out, list, RAVEN's workflow templates, each with its form
  """
  return workflowsModule.catalog()


@app.get('/api/workflows/models')
def workflowModels(dir: str = ''):
  """
    @ In, dir, str, the deck folder
    @ Out, list, Python models in it, with the inputs and outputs read from their source
  """
  return workflowsModule.models(dir) if dir else []


@app.get('/api/workflows/data')
def workflowData(dir: str = ''):
  """
    @ In, dir, str, the deck folder
    @ Out, list, CSV files in it, with the columns of their header row
  """
  return workflowsModule.datasets(dir) if dir else []


class WorkflowRequest(BaseModel):
  """ Answers to a workflow's form, and the folder the deck will live in. """
  answers: dict
  dir: str | None = None


@app.post('/api/workflows/{workflowId}')
def workflowBuild(workflowId: str, request: WorkflowRequest):
  """
    @ In, workflowId, str, workflow id
    @ In, request, WorkflowRequest, answers and deck folder
    @ Out, dict, {'xml', 'name', 'dir', 'validation', 'warnings'}; 422 {'field', 'message'} for a wrong answer
  """
  try:
    return workflowsModule.build(workflowId, request.answers, request.dir)
  except KeyError as err:
    raise HTTPException(404, str(err).strip('"\''))
  except workflowsModule.WorkflowInputError as err:
    raise HTTPException(422, {'field': err.field, 'message': err.message})


@app.get('/api/companions')
def companionList(block: str, type: str, subType: str | None = None, entities: str | None = None, limit: int = 8):   # pylint: disable=redefined-builtin
  """
    What usually goes with an entity, mined from RAVEN's test and user-guide decks.
    @ In, block, str, the entity's block (e.g. Samplers)
    @ In, type, str, the entity's tag (e.g. MonteCarlo)
    @ In, subType, str, optional, its subType
    @ In, entities, str, optional, JSON list of the deck's entities ({'block', 'type', 'subType'})
    @ In, limit, int, optional, max suggestions
    @ Out, list, suggestions (see companions.suggest)
  """
  try:
    have = companionsModule.parseEntities(entities)
  except ValueError as err:
    raise HTTPException(400, str(err))
  return companionsModule.suggest(block, type, subType or None, have, limit)


@app.get('/api/companions/templates')
def companionTemplates(entities: str = '[]'):
  """
    Workflow templates a partial deck could be finished as.
    @ In, entities, str, JSON list of the deck's entities ({'block', 'type', 'subType'})
    @ Out, list, matches (see companions.templateMatch)
  """
  try:
    have = companionsModule.parseEntities(entities)
  except ValueError as err:
    raise HTTPException(400, str(err))
  return companionsModule.templateMatch(have)


@app.get('/api/snippets')
def snippetList(block: str, type: str, subType: str | None = None, uses: bool = True):   # pylint: disable=redefined-builtin
  """
    Filled-in blocks of one entity kind, cut from RAVEN's user-guide and test decks, best first.
    @ In, block, str, the entity's block (e.g. Samplers)
    @ In, type, str, the entity's tag (e.g. MonteCarlo)
    @ In, subType, str, optional, its subType (none: every subType of the type)
    @ In, uses, bool, optional, add what each block references in its deck (for "Insert with what it uses")
    @ Out, list, snippets (see snippets.snippetsFor)
  """
  return snippetsModule.snippetsFor(block, type, subType or None, withUses=uses)


@app.get('/api/snippets/counts')
def snippetCounts():
  """
    @ In, None
    @ Out, dict, {"Samplers|MonteCarlo|*" or "Models|ROM|MSR": number of snippets}
  """
  return snippetsModule.counts()


class Locate(BaseModel):
  """ A deck opened from a file, to find where it lives. """
  name: str
  xml: str


@app.post('/api/decks/locate')
def locateDeck(request: Locate):
  """
    Where a deck opened from a file can run from: the folders holding an identical copy, and
    whether it needs one at all (relative ModuleToLoad, input files, includes).
    @ In, request, Locate, file name and content
    @ Out, dict, {'needsFolder': bool, 'folders': [str]}
  """
  needs = examplesModule.needsFolder(request.xml)
  return {'needsFolder': needs, 'folders': examplesModule.locate(request.name, request.xml) if needs else []}


class Explore(BaseModel):
  name: str
  text: str


@app.post('/api/explore')
def exploreFile(request: Explore):
  """
    An installed plugin's explorer for an input file (its geometry beside the text), if any
    plugin recognizes the file.
    @ In, request, Explore, file name and content
    @ Out, dict, {'explorer': {...} or None}
  """
  return {'explorer': pluginhooksModule.explore(runscanModule.HOOKS, request.name, request.text)}


@app.get('/api/decks/dirs')
def deckDirs(path: str = ''):
  """
    Folders inside a folder, for picking where a deck lives.
    @ In, path, str, optional, folder (the RAVEN checkout when empty)
    @ Out, dict, {'path', 'parent', 'dirs': [{'name', 'path', 'decks'}]}
  """
  root = Path(path).expanduser().resolve() if path else Path(__file__).resolve().parents[2]
  if not root.is_dir():
    raise HTTPException(404, f'no folder {root}')
  dirs = []
  for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
    if child.is_dir() and not child.name.startswith('.'):
      try:
        decks = sum(1 for f in child.iterdir() if f.suffix == '.xml')
      except OSError:
        decks = 0
      dirs.append({'name': child.name, 'path': str(child), 'decks': decks})
  return {'path': str(root), 'parent': str(root.parent) if root.parent != root else None, 'dirs': dirs}


@app.post('/api/runs')
def startRun(request: RunRequest):
  """
    Start RAVEN on a deck.
    @ In, request, RunRequest, the deck and where its relative paths resolve
    @ Out, dict, run summary
  """
  return RUNS.start(request.xml, request.name, request.workingDir, request.ignoreVersions, request.interfaceCheck).summary()


@app.get('/api/runs')
def listRuns():
  """
    @ In, None
    @ Out, list, runs started by this server, newest first
  """
  return RUNS.all()


@app.get('/api/runs/{runId}')
def runStatus(runId: str, offset: int = 0):
  """
    Status and new log text of a run.
    @ In, runId, str, run id
    @ In, offset, int, optional, log bytes the caller already has
    @ Out, dict, {'run', 'log': {'text', 'offset'}}
  """
  run = RUNS.get(runId)
  if run is None:
    raise HTTPException(404, f'unknown run {runId}')
  return {'run': run.summary(), 'log': RUNS.log(runId, offset)}


@app.get('/api/runs/{runId}/outputs')
def runOutputs(runId: str):
  """
    Files the run wrote into the deck's working directory (plots, printed data), newest first.
    @ In, runId, str, run id
    @ Out, dict, {'folder', 'files': [{'path', 'name', 'kind', 'size', 'modified'}]}
  """
  out = RUNS.outputs(runId)
  if out is None:
    raise HTTPException(404, f'unknown run {runId}')
  return out


@app.get('/api/runs/{runId}/file/{relPath:path}')
def runFile(runId: str, relPath: str):
  """
    One output file of a run, for the Outputs view to embed.
    @ In, runId, str, run id
    @ In, relPath, str, path inside the run's working directory
    @ Out, FileResponse, the file
  """
  path = RUNS.outputFile(runId, relPath)
  if path is None:
    raise HTTPException(404, f'no output {relPath} in run {runId}')
  return FileResponse(path)


@app.get('/api/runs/{runId}/csv/{relPath:path}')
def runCsv(runId: str, relPath: str, maxRows: int = csvdataModule.MAX_ROWS_DEFAULT):
  """
    A printed CSV of a run, thinned to at most maxRows evenly strided rows, for plotting a file too
    large to send whole. Same path rules as runFile: only files inside the run's working directory.
    @ In, runId, str, run id
    @ In, relPath, str, path of a .csv inside the run's working directory
    @ In, maxRows, int, optional, most data rows to return
    @ Out, dict, {'columns', 'rows', 'total', 'step'}, see csvdata.sampleCsv
  """
  path = RUNS.outputFile(runId, relPath)
  if path is None:
    raise HTTPException(404, f'no output {relPath} in run {runId}')
  if path.suffix.lower() != '.csv':
    raise HTTPException(400, f'{relPath} is not a CSV file')
  return csvdataModule.sampleCsv(path, maxRows)


# ---- output dashboard: any run folder, its figures recognized from the deck that wrote them ----
runscanModule.configure(Path(__file__).resolve().parents[2], [Path(p) for p in examplesModule.pluginRoots()])


def _runFolder(run):
  """
    Where a run wrote its figures: the deck's WorkingDir, resolved from the folder RAVEN ran in.
    @ In, run, runs.Run, the run
    @ Out, folder, Path, the folder
  """
  import xml.etree.ElementTree as ET
  try:
    text = (ET.parse(run.logPath.parent / 'deck.xml').getroot().findtext('RunInfo/WorkingDir') or '.').strip()
  except (ET.ParseError, OSError):
    text = '.'
  folder = Path(text)
  return folder if folder.is_absolute() else (run.deckPath.parent / folder).resolve()


def _isRunFolder(folder, figures):
  """
    Whether a folder is a RAVEN run's output (not just images): Studio kept its deck there, or a
    <Simulation> deck in the folder or its parent names it as its WorkingDir.
    @ In, folder, Path, candidate
    @ In, figures, list, figure files in it
    @ Out, deck, str or None, the deck that wrote it
  """
  import re
  import xml.etree.ElementTree as ET
  if (folder / 'deck.xml').is_file():
    return 'deck.xml'
  for deck in [*folder.glob('*.xml'), *folder.parent.glob('*.xml')]:
    try:
      if deck.stat().st_size > 5_000_000:
        continue
      root = ET.parse(deck).getroot()
    except (ET.ParseError, OSError):
      continue
    if root.tag != 'Simulation':
      continue
    wd = (root.findtext('RunInfo/WorkingDir') or '.').strip()
    target = Path(wd).resolve() if Path(wd).is_absolute() else (deck.parent / wd).resolve()
    names = tuple(p.attrib.get('name') for p in root.iter('Plot') if p.attrib.get('name'))
    if target == folder.resolve() and names and any(re.sub(r'^\d+-', '', f.stem).startswith(names) for f in figures):
      return deck.name
  return None


@app.get('/api/results/runs')
def resultRuns(limit: int = 40):
  """
    Runs whose figures the dashboard can show, newest first: this session's Studio runs, then RAVEN
    run folders found under the Studio run folder, the RAVEN tests and the installed plugins.
    @ In, limit, int, optional, max entries
    @ Out, dict, {'runs': [{'name', 'path', 'deck', 'figures', 'modified', 'studio'}]}
  """
  out, seen = [], set()
  for summary in RUNS.all():
    run = RUNS.get(summary['id'])
    folder = _runFolder(run)
    if folder.is_dir() and folder not in seen:
      figs = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in runscanModule.FIGURE_EXT]
      if figs:
        seen.add(folder)
        out.append({'name': summary['name'], 'path': str(folder), 'deck': summary['name'], 'figures': len(figs),
                    'modified': max(f.stat().st_mtime for f in figs), 'studio': summary['status']})
  roots = [Path(os.environ.get('RAVEN_STUDIO_RUNS', Path(__file__).resolve().parents[2] / 'webui_runs')),
           Path(__file__).resolve().parents[2] / 'tests', *[Path(p) for p in examplesModule.pluginRoots()]]
  def walk(d, level):
    if d in seen or d.name.startswith(('.', '_')) or d.name in ('node_modules', 'gold', 'frames'):
      return
    seen.add(d)
    try:
      entries = list(d.iterdir())
    except OSError:
      return
    figs = [f for f in entries if f.is_file() and f.suffix.lower() in runscanModule.FIGURE_EXT and not runscanModule.SKIP.match(f.name)]
    if figs:
      deck = _isRunFolder(d, figs)
      if deck:
        out.append({'name': d.name, 'path': str(d), 'deck': deck, 'figures': len(figs),
                    'modified': max(f.stat().st_mtime for f in figs), 'studio': None})
    if level < 6:
      for e in entries:
        if e.is_dir():
          walk(e, level + 1)
  for root in roots:
    if root.is_dir():
      walk(root, 0)
  studio = [r for r in out if r['studio']]
  rest = sorted((r for r in out if not r['studio']), key=lambda r: -r['modified'])
  return {'runs': (studio + rest)[:limit]}


@app.get('/api/results/dirs')
def resultDirs(path: str = ''):
  """
    Folders inside a folder with their figure counts, for browsing to an old run.
    @ In, path, str, optional, folder (the user's home when empty)
    @ Out, dict, {'path', 'parent', 'figures', 'dirs': [{'name', 'path', 'figures'}]}
  """
  root = Path(path).expanduser().resolve() if path else Path.home()
  if not root.is_dir():
    raise HTTPException(404, f'no folder {root}')
  count = lambda d: sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in runscanModule.FIGURE_EXT)
  dirs = []
  for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
    if child.is_dir() and not child.name.startswith('.'):
      try:
        n = count(child)
      except OSError:
        n = 0
      dirs.append({'name': child.name, 'path': str(child), 'figures': n})
  return {'path': str(root), 'parent': str(root.parent) if root.parent != root else None, 'figures': count(root), 'dirs': dirs}


@app.get('/api/results/scan')
def resultScan(path: str):
  """
    The figures in a run folder, recognized from the deck that wrote them (see runscan.scan).
    @ In, path, str, the folder
    @ Out, dict, {'folder', 'decks', 'categories', 'figures'}
  """
  folder = Path(path).expanduser()
  if _notWrittenYet(folder):   # a working directory RAVEN has not made: nothing to show, not an error
    return {'folder': str(folder.resolve()), 'exists': False, 'decks': [], 'categories': [], 'figures': []}
  if not folder.is_dir():
    raise HTTPException(404, f'no folder {folder}')
  return runscanModule.scan(folder)


@app.get('/api/results/file')
def resultFile(root: str, path: str):
  """
    One file of a scanned run folder (nothing outside it).
    @ In, root, str, the run folder
    @ In, path, str, path inside it
    @ Out, FileResponse, the file
  """
  return FileResponse(_resultTarget(root, path))


def _notWrittenYet(folder):
  """
    Whether a run folder is one RAVEN has not written yet: an absolute path with nothing at it (a run
    that failed or made no files before its WorkingDir was created). A file in its place, a relative
    path or an empty one stays an error.
    @ In, folder, Path, the folder as asked (user expanded)
    @ Out, missing, bool, True when nothing is there yet
  """
  return folder.is_absolute() and not folder.exists() and not folder.is_symlink()


def _resultFolder(run):
  """
    A run folder named by the Results view: any existing folder, as the dashboard routes accept.
    @ In, run, str, the folder
    @ Out, folder, Path, the resolved folder (HTTP 404 when it is not a folder)
  """
  folder = Path(run).expanduser().resolve() if run else None
  if folder is None or not folder.is_dir():
    raise HTTPException(404, f'no folder {run}')
  return folder


def _resultTarget(root, path):
  """
    A file inside a run folder; anything resolving outside it (`..`, absolute paths, symlinks) is refused.
    @ In, root, str, the run folder
    @ In, path, str, path inside it
    @ Out, target, Path, the resolved file (HTTP 404 when it is not a file inside the folder)
  """
  base = Path(root).expanduser().resolve()
  target = fileInside(base, path) if path else None
  if target is None or target == base:
    raise HTTPException(404, f'{path} is not in {base}')
  return target


def _writerOf(folder):
  """
    The deck that writes into a folder, when it can be told: a Studio run of this session whose working
    directory it is, else a <Simulation> deck in the folder or its parent whose WorkingDir names it.
    @ In, folder, Path, the resolved folder
    @ Out, writer, dict, {'deck', 'deckDir', 'runId'} (None where unknown)
  """
  import xml.etree.ElementTree as ET
  for summary in RUNS.all():
    run = RUNS.get(summary['id'])
    if run is not None and run.workingDir is not None and Path(run.workingDir).resolve() == folder:
      scratch = run.deckPath.parent == run.logPath.parent
      return {'deck': run.name, 'deckDir': None if scratch else str(run.deckPath.parent), 'runId': run.id}
  for deck in sorted([*folder.glob('*.xml'), *folder.parent.glob('*.xml')]):
    if deck.name.startswith('.'):
      continue
    try:
      if deck.stat().st_size > 5_000_000:
        continue
      root = ET.parse(deck).getroot()
    except (ET.ParseError, OSError):
      continue
    if root.tag != 'Simulation':
      continue
    wd = (root.findtext('RunInfo/WorkingDir') or '.').strip()
    target = Path(wd).resolve() if Path(wd).is_absolute() else (deck.parent / wd).resolve()
    if target == folder:
      return {'deck': deck.name, 'deckDir': str(deck.parent), 'runId': None}
  return {'deck': None, 'deckDir': None, 'runId': None}


@app.get('/api/results/files')
def resultFiles(run: str):
  """
    Output files of any run folder (plots, printed CSVs, text, PDFs), for the Results view's Data files.
    Read-only; the same folders as the dashboard routes.
    @ In, run, str, the run folder
    @ Out, dict, {'folder', 'exists', 'files', 'total', 'truncated', 'modified', 'deck', 'deckDir', 'runId'};
      a folder not written yet answers exists False and no files (HTTP 404 only for a bad request)
  """
  asked = Path(run).expanduser() if run else None
  if asked is not None and _notWrittenYet(asked):
    folder = asked.resolve()
    out = {'folder': str(folder), 'exists': False, 'files': [], 'total': 0, 'truncated': False, 'modified': None}
    out.update(_writerOf(folder))
    return out
  folder = _resultFolder(run)
  out = listOutputs(folder)
  out['exists'] = True
  out['modified'] = max((f['modified'] for f in out['files']), default=None)
  out.update(_writerOf(folder))
  return out


@app.get('/api/results/csv')
def resultCsv(run: str, path: str, maxRows: int = csvdataModule.MAX_ROWS_DEFAULT):
  """
    A printed CSV of any run folder, thinned to at most maxRows evenly strided rows (see runCsv).
    @ In, run, str, the run folder
    @ In, path, str, path of a .csv inside it
    @ In, maxRows, int, optional, most data rows to return
    @ Out, dict, {'columns', 'rows', 'total', 'step'}, see csvdata.sampleCsv
  """
  target = _resultTarget(_resultFolder(run), path)
  if target.suffix.lower() != '.csv':
    raise HTTPException(400, f'{path} is not a CSV file')
  return csvdataModule.sampleCsv(target, maxRows)


@app.post('/api/runs/{runId}/stop')
def stopRun(runId: str):
  """
    @ In, runId, str, run id
    @ Out, dict, {'stopped': bool}
  """
  return {'stopped': RUNS.stop(runId)}


@app.get('/api/env')
def environment(refresh: bool = False):
  """
    Whether the Python environment RAVEN will run in matches this RAVEN's dependencies.xml.
    @ In, refresh, bool, optional, run the check again
    @ Out, dict, see envcheck.check
  """
  return envcheck.check(refresh)


@app.on_event('startup')
def _startEnvCheck():
  """
    @ In, None
    @ Out, None
  """
  envcheck.warmUp()


@app.get('/api/health')
def health():
  """
    @ In, None
    @ Out, dict, liveness and RAVEN location
  """
  import ravenframework
  return {'ok': True, 'raven': os.path.dirname(os.path.dirname(ravenframework.__file__))}


if FRONTEND.is_dir():
  app.mount('/assets', StaticFiles(directory=FRONTEND / 'assets'), name='assets')

  @app.get('/{path:path}')
  def frontend(path: str):
    """
      Single-page app: every non-API path serves index.html.
      @ In, path, str, requested path
      @ Out, FileResponse, the file
    """
    target = FRONTEND / path
    return FileResponse(target if path and target.is_file() else FRONTEND / 'index.html')


if __name__ == '__main__':
  import argparse
  import uvicorn
  import getpass
  import socket
  from . import launch
  parser = argparse.ArgumentParser(description='RAVEN GUI server')
  parser.add_argument('--mode', choices=launch.MODES, default=None,
                      help=f'auto (default) = local; local = 127.0.0.1; private/public = 0.0.0.0. '
                           f'Default from {launch.MODE_ENV}.')
  parser.add_argument('--host', default=None, help='bind address; overrides --mode')
  parser.add_argument('--port', type=int, default=8765)
  args = parser.parse_args()
  try:
    bind = launch.resolveBind(args.mode, args.host, os.environ)
  except ValueError as err:
    parser.error(str(err))
  for line in launch.startupLines(bind, args.port, os.environ, socket.gethostname(), getpass.getuser()):
    print(line, flush=True)
  uvicorn.run(app, host=bind['host'], port=args.port)

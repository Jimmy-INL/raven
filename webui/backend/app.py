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

from . import examples as examplesModule
from . import schema as schemaModule
from .docs import summary, toMarkdown
from .runs import RunManager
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
    subTyped = {entity.split('.', 1)[1]: sorted(subs) for entity, subs in s['subTypes'].items()
                if entity.split('.', 1)[0] == block}
    summaries = _distinct({name: node.get('summary', '') for name, node in entry['entities'].items()})
    out[block] = {'description': entry['description'], 'entities': sorted(entry['entities']), 'subTyped': subTyped,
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
  if subType is None:
    return node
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


@app.post('/api/runs')
def startRun(request: RunRequest):
  """
    Start RAVEN on a deck.
    @ In, request, RunRequest, the deck and where its relative paths resolve
    @ Out, dict, run summary
  """
  return RUNS.start(request.xml, request.name, request.workingDir, request.ignoreVersions).summary()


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


@app.post('/api/runs/{runId}/stop')
def stopRun(runId: str):
  """
    @ In, runId, str, run id
    @ Out, dict, {'stopped': bool}
  """
  return {'stopped': RUNS.stop(runId)}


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
  parser = argparse.ArgumentParser(description='RAVEN GUI server')
  parser.add_argument('--host', default='127.0.0.1')
  parser.add_argument('--port', type=int, default=8765)
  args = parser.parse_args()
  uvicorn.run(app, host=args.host, port=args.port)

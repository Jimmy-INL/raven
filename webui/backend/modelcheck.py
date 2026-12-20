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
  What a Python ExternalModel reads and sets, read from its source without running it, and the deck
  checks built on it: the model file exists, every declared output is set, and the time variable of
  the histories it writes is set. The input specs cannot see these; RAVEN only finds them mid-run.
"""
import ast
import posixpath
from pathlib import Path

# helpers that set a name on the RAVEN container when called as helper(raven, 'name', value)
SETTERS = ('setattr',)
# the module functions RAVEN calls with the container as first argument, in the order it calls them
ENTRY_POINTS = ('_readMoreXML', 'initialize', 'createNewInput', 'run')


def scanModel(path):
  """
    Inputs and outputs of an ExternalModel module. In RAVEN's entry points (run, initialize,
    _readMoreXML, createNewInput), the names read from the first argument (raven.x, helper(raven, 'x'))
    are inputs; the names assigned to it (raven.y = ..., raven.y[i] = ..., setattr(raven, 'y', ...))
    outputs.
    @ In, path, Path, Python file
    @ Out, info, dict or None, {'inputs', 'outputs', 'complete'}; None when the file has no run(..)
      function. complete is False when names may be read or set where the scan cannot see: an entry
      point passes the container on (e.g. compute(raven)) or names it by a computed name, or the module
      has createNewInput (whose returned dictionary adds variables).
  """
  try:
    tree = ast.parse(Path(path).read_text(encoding='utf-8', errors='replace'))
  except (SyntaxError, ValueError, OSError):
    return None
  functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.args.args}
  if 'run' not in functions:
    return None
  uses = []      # (function order, lineno, col, name, isStore)
  complete = 'createNewInput' not in functions
  for order, fname in enumerate(ENTRY_POINTS):
    func = functions.get(fname)
    if func is None:
      continue
    holder = func.args.args[0].arg
    parents = {id(c): n for n in ast.walk(func) for c in ast.iter_child_nodes(n)}
    seen = set()   # ids of the holder Name nodes accounted for
    for node in ast.walk(func):
      if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == holder:
        parent = parents.get(id(node))
        # raven.y[i] = ... writes y as surely as raven.y = ...
        isStore = isinstance(node.ctx, ast.Store) or (isinstance(parent, ast.Subscript) and parent.value is node
                                                      and isinstance(parent.ctx, ast.Store))
        uses.append((order, node.lineno, node.col_offset, node.attr, isStore))
        seen.add(id(node.value))
      elif isinstance(node, ast.Call):
        # helpers called with the holder and a name, e.g. getattr(raven, 'x'), get_from_raven(raven, 'x', 0)
        args = node.args
        if args and isinstance(args[0], ast.Name) and args[0].id == holder and len(args) > 1 \
           and isinstance(args[1], ast.Constant) and isinstance(args[1].value, str) and args[1].value.isidentifier():
          isSet = isinstance(node.func, ast.Name) and node.func.id in SETTERS
          uses.append((order, args[1].lineno, args[1].col_offset, args[1].value, isSet))
          seen.add(id(args[0]))
    complete = complete and all(id(n) in seen for n in ast.walk(func)
                                if isinstance(n, ast.Name) and n.id == holder and isinstance(n.ctx, ast.Load))
  assigned, read = [], []
  for *_, name, isStore in sorted(uses):   # entry-point, then source order
    target = assigned if isStore else read
    if name not in target:
      target.append(name)
  return {'inputs': [n for n in read if n not in assigned], 'outputs': assigned, 'complete': complete}


def _names(text):
  """
    @ In, text, str, a comma-separated list
    @ Out, names, list, its entries
  """
  return [n.strip() for n in (text or '').split(',') if n.strip()]


def _modelFile(module, deckDir, workingDir):
  """
    The file RAVEN loads for <ExternalModel ModuleToLoad=...>: resolved against the working directory.
    @ In, module, str, ModuleToLoad
    @ In, deckDir, str, the deck folder
    @ In, workingDir, str, the deck's WorkingDir (relative to the deck folder, or absolute)
    @ Out, path, Path, the Python file
  """
  module = module if module.endswith('.py') else module + '.py'
  base = Path(deckDir).expanduser() / (workingDir or '.')
  return Path(posixpath.normpath(str(base / module))) if not Path(module).is_absolute() else Path(module)


def checkModels(root, deckDir):
  """
    Checks the deck's Python ExternalModels against their source.
    @ In, root, xml.etree.ElementTree.Element, the <Simulation> node (ExternalXML already expanded)
    @ In, deckDir, str, the deck folder
    @ Out, errors, list, [{'path', 'message'}]
  """
  errors = []
  workingDir = (root.findtext('RunInfo/WorkingDir') or '').strip()
  pivots = {}   # HistorySet name -> pivot parameter (RAVEN's default is time)
  for hist in root.findall('DataObjects/HistorySet'):
    pivots[hist.get('name')] = (hist.findtext('options/pivotParameter') or 'time').strip()
  for model in root.findall('Models/ExternalModel'):
    name, module = model.get('name'), (model.get('ModuleToLoad') or '').strip()
    if not module:
      continue
    path = f'Simulation.Models.ExternalModel[{name}]'
    # RAVEN tries the working directory first, then the folder RAVEN starts in (the deck folder)
    candidates = [_modelFile(module, deckDir, workingDir), _modelFile(module, deckDir, '.')]
    source = next((c for c in candidates if c.is_file()), None)
    if source is None:
      errors.append({'path': path, 'message': f'ModuleToLoad "{module}" is not a file: RAVEN looks for '
                                              f'{candidates[0]} (relative to the WorkingDir) and then {candidates[1]}.'})
      continue
    info = scanModel(source)
    if info is None or not info['complete']:
      continue   # no run(), or the model sets names where the scan cannot see them
    sets = info['outputs']
    found = ', '.join(sets) or 'nothing'
    # an output that is also an input (or that the model reads) is filled by RAVEN from the sampler
    passed = set(_names(model.findtext('inputs'))) | set(info['inputs'])
    missing = [o for o in _names(model.findtext('outputs')) if o not in sets and o not in passed]
    if missing:
      errors.append({'path': f'{path}.outputs', 'message': f'{source.name} never sets {", ".join(missing)} '
                                                           f'(it sets {found}); RAVEN stops when an output is missing.'})
    # the histories this model writes need their time variable from it
    for step in root.findall('Steps/MultiRun'):
      if (step.findtext('Model') or '').strip() != name:
        continue
      for out in step.findall('Output'):
        target = (out.text or '').strip()
        if out.get('class') == 'DataObjects' and target in pivots and pivots[target] not in sets:
          errors.append({'path': f'Simulation.DataObjects.HistorySet[{target}]',
                         'message': f'the time variable "{pivots[target]}" of {target} is not set by {source.name} '
                                    f'(it sets {found}); give the name of the array it sets for time.'})
  return errors

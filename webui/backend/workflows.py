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
  Workflow templates for RAVEN Studio: the catalog of RAVEN's workflow templates
  (ravenframework/InputTemplates/Workflows), a scan of the Python models in a folder (so the form can
  offer their inputs and outputs), and building a deck from the answers, validated like any other deck.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import csv
from pathlib import Path

from ravenframework.InputTemplates import Workflows
from ravenframework.InputTemplates.Workflows import WorkflowInputError

from .validate import validateDeck
from .modelcheck import scanModel

MAX_MODELS = 200


def catalog():
  """
    @ In, None
    @ Out, list, every workflow with its form (see WorkflowTemplate.info)
  """
  return Workflows.catalog()


def models(folder):
  """
    The Python models in a folder and its subfolders (one level), for the form's model picker.
    @ In, folder, str, the deck folder
    @ Out, list, [{'file': path relative to the folder, 'inputs', 'outputs'}]
  """
  root = Path(folder).expanduser()
  if not root.is_dir():
    return []
  found = []
  candidates = sorted(root.glob('*.py')) + sorted(root.glob('*/*.py'))
  for path in candidates[:MAX_MODELS]:
    info = scanModel(path)
    if info is not None:
      found.append({'file': path.relative_to(root).as_posix(), 'inputs': info['inputs'], 'outputs': info['outputs']})
  return found


def datasets(folder):
  """
    The CSV files in a folder and its subfolders (one level), with their columns, for the form's data
    picker. Only the header row is read.
    @ In, folder, str, the deck folder
    @ Out, list, [{'file': path relative to the folder, 'columns'}]
  """
  root = Path(folder).expanduser()
  if not root.is_dir():
    return []
  found = []
  candidates = sorted(root.glob('*.csv')) + sorted(root.glob('*/*.csv'))
  for path in candidates[:MAX_MODELS]:
    try:
      with open(path, newline='', encoding='utf-8') as handle:
        header = next(csv.reader(handle), [])
    except (OSError, UnicodeDecodeError, csv.Error):
      continue
    columns = [c.strip() for c in header if c.strip()]
    if columns:
      found.append({'file': path.relative_to(root).as_posix(), 'columns': columns})
  return found


def build(wid, answers, folder=None):
  """
    The deck for these answers, validated with RAVEN's InputData specs.
    @ In, wid, str, workflow id
    @ In, answers, dict, answers keyed by field name
    @ In, folder, str, optional, the folder the deck will live in (relative paths resolve from it)
    @ Out, result, dict, {'xml', 'name', 'dir', 'validation', 'warnings'}
  """
  template = Workflows.get(wid)
  xml = template().buildXML(answers)
  warnings = []
  model = (answers or {}).get('model')
  modelFile = model.get('file') if isinstance(model, dict) else model
  modelPath = Path(folder).expanduser() / modelFile if folder and modelFile else None
  if modelPath is not None and not modelPath.is_file():
    warnings.append(f'The model file {modelFile} is not in {folder}; RAVEN will not find it when the deck runs.')
  # a time variable the model never sets fails at the first run; say so on the field
  pivot = str((answers or {}).get('pivot') or '').strip()
  info = scanModel(modelPath) if pivot and modelPath is not None and modelPath.is_file() else None
  if info is not None and info['complete'] and pivot not in info['outputs']:
    raise WorkflowInputError('pivot', f'{modelPath.name} does not set "{pivot}"; it sets '
                                      f'{", ".join(info["outputs"]) or "nothing"}. Give the one that holds the time.')
  dataFile = (answers or {}).get('data')
  if folder and isinstance(dataFile, str) and dataFile.strip() and not (Path(folder).expanduser() / dataFile.strip()).is_file():
    warnings.append(f'The data file {dataFile.strip()} is not in {folder}; RAVEN will not find it when the deck runs.')
  return {'xml': xml, 'name': f'{wid}.xml', 'dir': folder, 'validation': validateDeck(xml, folder),
          'warnings': warnings}


__all__ = ['catalog', 'models', 'datasets', 'build', 'WorkflowInputError']

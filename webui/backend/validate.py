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
  Deck validation for the RAVEN GUI. Each entity of a deck is parsed with the same InputData spec
  RAVEN uses (errors collected instead of raised), so the GUI reports exactly what RAVEN would
  reject, with the path to the offending node. Nothing is run.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import importlib
import xml.etree.ElementTree as ET

from . import schema as schemaModule
from .modelcheck import checkModels


def _specFor(block, node):
  """
    InputData spec for one entity node of a block, including its subType spec when it has one.
    @ In, block, str, top-level block name (e.g. 'Samplers')
    @ In, node, ET.Element, the entity node (e.g. <MonteCarlo>)
    @ Out, spec, InputData.ParameterInput subclass or None, the spec (None if the block has no factory)
    @ Out, problem, str or None, why no spec could be built
  """
  module = schemaModule.BLOCKS.get(block)
  if module is None:
    return None, None
  factory = importlib.import_module(module).factory
  if node.tag not in factory.knownTypes():
    return None, f'unknown {block} type "{node.tag}"; valid: {", ".join(sorted(factory.knownTypes()))}'
  cls = factory.returnClass(node.tag)
  # Plot with subType GeneralPlot (the default) is read by legacy XML code (PlotEntity._readMoreXML)
  if node.tag == 'Plot' and node.attrib.get('subType', 'GeneralPlot').strip() == 'GeneralPlot':
    return None, None
  if not _usesInputData(cls):
    return None, None   # read by legacy XML code in RAVEN; the spec does not describe it
  subFactory = getattr(cls, 'interfaceFactory', None)
  subType = node.attrib.get('subType', getattr(cls, 'defaultInterface', None))
  if subFactory is not None and subType is not None and subType not in subFactory.knownTypes():
    return None, f'unknown subType "{subType}" for <{node.tag}>; valid: {", ".join(sorted(subFactory.knownTypes()))}'
  try:
    # same call RAVEN makes: entities that pick their spec by subType take the XML node
    spec = cls.getInputSpecification(xml=node) if _takesXML(cls) else cls.getInputSpecification()
  except Exception as err:
    return None, f'could not build the input spec for <{node.tag}>: {type(err).__name__}: {err}'
  return spec, None


def _takesXML(cls):
  """
    Whether the entity's getInputSpecification selects the spec from the XML node (subType entities).
    @ In, cls, type, entity class
    @ Out, takes, bool, True if it accepts an xml argument
  """
  import inspect
  try:
    return 'xml' in inspect.signature(cls.getInputSpecification).parameters
  except (TypeError, ValueError):
    return False


def _usesInputData(cls):
  """
    Whether RAVEN reads this entity through its InputData spec. Entities that override _readMoreXML
    without calling parseXML (e.g. Files) are read by hand-written XML code, so validating them
    against the spec would report errors RAVEN does not raise.
    @ In, cls, type, entity class
    @ Out, uses, bool, True if the spec governs parsing
  """
  import inspect
  for klass in cls.__mro__:
    reader = klass.__dict__.get('_readMoreXML')
    if reader is None:
      continue
    try:
      source = inspect.getsource(reader)
    except (OSError, TypeError):
      return True
    return 'parseXML' in source or 'parseNode' in source or '_readMoreXMLbase' in source
  return True


def validateDeck(text, workingDir=None):
  """
    Validate a RAVEN deck against the InputData specs and, with its folder, its Python models against
    their source (modelcheck.checkModels).
    @ In, text, str, the XML deck
    @ In, workingDir, str, optional, the deck folder: resolves <ExternalXML> nodes and the models (both
      skipped when None)
    @ Out, result, dict, {'ok': bool, 'errors': [{'path', 'message'}], 'entities': int checked by spec,
          'legacy': int read by legacy XML code (not checkable), 'externalSkipped': int unresolved includes}
  """
  errors = []
  try:
    root = ET.fromstring(text)
  except ET.ParseError as err:
    line, col = getattr(err, 'position', (None, None))
    return {'ok': False, 'entities': 0, 'errors': [{'path': '', 'line': line, 'column': col,
                                                     'message': f'XML is not well formed: {err}'}]}
  if workingDir is not None:
    from ravenframework.utils import xmlUtils
    try:
      xmlUtils.expandExternalXML(root, workingDir)   # same preprocessing RAVEN applies
    except Exception as err:
      errors.append({'path': 'Simulation', 'message': f'could not expand <ExternalXML>: {type(err).__name__}: {err}'})
  if root.tag != 'Simulation':
    errors.append({'path': root.tag, 'message': 'the root node must be <Simulation>'})
  known = set(schemaModule.BLOCKS) | {'TestInfo', 'VariableGroups'}
  count = 0
  legacy = 0
  skipped = sum(1 for _ in root.iter('ExternalXML'))
  for block in root:
    if block.tag == 'ExternalXML' and workingDir is None:
      continue   # resolved against the deck's directory; skipped when validating text alone
    if block.tag not in known:
      errors.append({'path': f'Simulation.{block.tag}', 'message': f'unknown block <{block.tag}>'})
      continue
    for entity in block:
      if not isinstance(entity.tag, str):
        continue   # comments
      if entity.tag == 'ExternalXML':
        continue   # only reachable when there is no working directory to resolve it against
      spec, problem = _specFor(block.tag, entity)
      path = f'Simulation.{block.tag}.{entity.tag}'
      name = entity.attrib.get('name')
      if name:
        path += f'[{name}]'
      if problem:
        errors.append({'path': path, 'message': problem})
        continue
      if spec is None:
        if schemaModule.BLOCKS.get(block.tag):
          legacy += 1   # RAVEN reads this entity with hand-written XML code, not its spec
        continue
      count += 1
      found = []
      try:
        spec().parseNode(entity, errorList=found, parentList=[path])
      except Exception as err:   # converters can raise directly
        found.append(f'{path}: {type(err).__name__}: {err}')
      for msg in found:
        # InputData prefixes each message with the dotted path to the node; split it off
        where, sep, text = msg.partition(': ')
        errors.append({'path': where, 'message': text} if sep and where.startswith(path) else {'path': path, 'message': msg})
  if workingDir is not None and root.tag == 'Simulation':
    errors.extend(checkModels(root, workingDir))   # what the specs cannot see: the Python models themselves
  return {'ok': not errors, 'entities': count, 'legacy': legacy, 'errors': errors, 'externalSkipped': skipped}

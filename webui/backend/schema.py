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
  Schema service for the RAVEN GUI: a JSON description of RAVEN's input, built from the same
  InputData specifications RAVEN uses to parse a deck (getInputSpecification), so the GUI can never
  drift from what RAVEN accepts.

  The schema has two parts:
    - blocks: the top-level <Simulation> children (Steps, Models, Samplers, ...), each with the
      entity types its factory registers (e.g. Samplers -> MonteCarlo, Grid, ...);
    - subTypes: for entities chosen by a subType attribute (Models ROM/PostProcessor/Code, Metrics Metric,
      OutStreams Plot), the spec of every registered subType, merged under the entity spec.
  Each node is {name, description, contentType, attributes, children, ordered, strict}; an attribute
  is {name, type, required, default, description, enum}; a child adds {minOccurs, maxOccurs}.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import builtins
import importlib

builtins.profile = getattr(builtins, 'profile', lambda f: f)

# block name -> (module holding `factory`, subType factories keyed by entity type)
BLOCKS = {
  'RunInfo': None,
  'Files': 'ravenframework.Files',
  'Distributions': 'ravenframework.Distributions',
  'Samplers': 'ravenframework.Samplers',
  'Optimizers': 'ravenframework.Optimizers',
  'Models': 'ravenframework.Models',
  'Functions': 'ravenframework.Functions',
  'Metrics': 'ravenframework.Metrics',
  'DataObjects': 'ravenframework.DataObjects',
  'Databases': 'ravenframework.Databases',
  'OutStreams': 'ravenframework.OutStreams',
  'Steps': 'ravenframework.Steps',
}
SUBTYPE_FACTORIES = {
  ('Models', 'ROM'): 'ravenframework.SupervisedLearning',
  ('Models', 'PostProcessor'): 'ravenframework.Models.PostProcessors',
  ('Models', 'Code'): 'ravenframework.CodeInterfaceClasses',
  ('OutStreams', 'Plot'): 'ravenframework.OutStreams.PlotInterfaces',
  ('Metrics', 'Metric'): 'ravenframework.Metrics.metrics',
}
_QUANTITY = {'zero_to_one': (0, 1), 'zero_to_infinity': (0, None), 'one': (1, 1), 'one_to_infinity': (1, None)}


def _typeInfo(inputType):
  """
    JSON description of an InputTypes class.
    @ In, inputType, InputTypes.InputType subclass or None, the content or attribute type
    @ Out, info, dict, {'type': name, 'xmlType': xsd type, 'enum': list or None}
  """
  if inputType is None:
    return {'type': None, 'xmlType': None, 'enum': None}
  enum = list(getattr(inputType, 'enumList', []) or []) or None
  return {'type': inputType.getName(), 'xmlType': inputType.getXMLType(), 'enum': enum}


def _description(text):
  """
    @ In, text, str or None, a spec description (LaTeX-flavored)
    @ Out, text, str, whitespace-normalized description
  """
  if not text or text.startswith('-- no description'):
    return ''
  return ' '.join(str(text).split())


def describeNode(spec, depth=0, maxDepth=40, seen=None):
  """
    JSON description of an InputData.ParameterInput class and its children.
    @ In, spec, InputData.ParameterInput subclass, the node spec
    @ In, depth, int, optional, current depth
    @ In, maxDepth, int, optional, guard against recursive specs
    @ In, seen, tuple, optional, ancestors (cycle guard)
    @ Out, node, dict, node description
  """
  seen = seen or ()
  node = {'name': spec.getName(), 'description': _description(getattr(spec, 'description', '')),
          'contentType': _typeInfo(spec.contentType), 'strict': bool(spec.strictMode),
          'ordered': spec.subOrder is not None, 'attributes': [], 'children': []}
  for name, data in spec.parameters.items():
    attribute = {'name': name, 'required': bool(data.get('required', False)),
                 'description': _description(data.get('description', ''))}
    attribute.update(_typeInfo(data.get('type')))
    default = data.get('default', 'no-default')
    attribute['default'] = None if default == 'no-default' else str(default)
    node['attributes'].append(attribute)
  if depth >= maxDepth or spec in seen:
    node['truncated'] = True
    return node
  quantities = {sub: q for sub, q in (spec.subOrder or [])}
  for sub in spec.subs:
    child = describeNode(sub, depth + 1, maxDepth, seen + (spec,))
    q = quantities.get(sub)
    child['minOccurs'], child['maxOccurs'] = _QUANTITY.get(getattr(q, 'name', 'zero_to_infinity'), (0, None))
    node['children'].append(child)
  return node


def _factory(module):
  """
    @ In, module, str, module path holding a `factory`
    @ Out, factory, EntityFactory, the factory
  """
  return importlib.import_module(module).factory


def buildSchema():
  """
    Build the full GUI schema from the running RAVEN.
    @ In, None
    @ Out, schema, dict, {'blocks': {...}, 'subTypes': {...}, 'errors': [...]}
  """
  import ravenframework.Simulation as simulationModule
  simulation = simulationModule.Simulation.getInputSpecification()
  topLevel = {sub.getName(): sub for sub in simulation.subs}
  schema = {'root': 'Simulation', 'blocks': {}, 'subTypes': {}, 'subGroups': {}, 'defaultSubTypes': {}, 'errors': []}
  try:
    from . import palette
  except ImportError:  # run as a script
    import palette
  documented = palette.documentedNames()
  for block, module in BLOCKS.items():
    entry = {'description': '', 'entities': {}}
    if block in topLevel:
      described = describeNode(topLevel[block])
      entry['description'] = described['description']
      entry['node'] = described
    if module is not None:
      factory = _factory(module)
      classes = {}
      for name in factory.knownTypes():
        try:
          classes[name] = factory.returnClass(name)
        except Exception:
          pass
      entry['hidden'] = sorted(palette.hiddenEntities(classes, documented))
      for entityType in sorted(factory.knownTypes()):
        try:
          spec = factory.returnClass(entityType).getInputSpecification()
          entry['entities'][entityType] = describeNode(spec)
        except Exception as err:   # report, do not hide, entities whose spec cannot be built
          schema['errors'].append({'block': block, 'entity': entityType, 'error': f'{type(err).__name__}: {err}'})
    schema['blocks'][block] = entry
  for (block, entityType), module in SUBTYPE_FACTORIES.items():
    factory = _factory(module)
    classes = {}
    for name in factory.knownTypes():
      try:
        classes[name] = factory.returnClass(name)
      except Exception:
        pass
    groups, hiddenSubs = palette.organize(block, entityType, classes, documented)
    schema['subGroups'][f'{block}.{entityType}'] = {'groups': groups, 'hidden': sorted(hiddenSubs)}
    subs = {}
    for subType in sorted(factory.knownTypes()):
      try:
        subs[subType] = describeNode(factory.returnClass(subType).getInputSpecification())
      except Exception as err:
        schema['errors'].append({'block': block, 'entity': f'{entityType}/{subType}', 'error': f'{type(err).__name__}: {err}'})
    schema['subTypes'][f'{block}.{entityType}'] = subs
    # the subType RAVEN uses when a deck gives none (an OutStreams Plot without subType is a GeneralPlot)
    try:
      default = getattr(_factory(BLOCKS[block]).returnClass(entityType), 'defaultInterface', None)
    except Exception:
      default = None
    if default in subs:
      schema['defaultSubTypes'][f'{block}.{entityType}'] = default
  # sections RAVEN reads by hand (no InputData children): RunInfo, TestInfo, VariableGroups
  try:
    from . import settings
  except ImportError:  # run as a script (python schema.py)
    import settings
  for block, node in settings.specs(lambda text: text).items():
    schema['blocks'][block] = {'description': node['description'], 'entities': {}, 'node': node, 'settings': True}
  return schema


if __name__ == '__main__':
  import json
  import sys
  out = buildSchema()
  json.dump(out, open(sys.argv[1], 'w') if len(sys.argv) > 1 else sys.stdout, indent=1)

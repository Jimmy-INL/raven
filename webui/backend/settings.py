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
Specs for the deck sections RAVEN reads by hand rather than from an InputData spec: RunInfo,
TestInfo and VariableGroups. RAVEN's Simulation spec lists RunInfo and TestInfo with no children
and does not list VariableGroups at all, so the GUI could not offer their settings.

  - RunInfo: exactly the tags Simulation.__readRunInfo accepts (read from its source, so a new
    setting appears without touching the GUI), described from the user manual (runInfo.tex).
  - TestInfo: the fields RAVEN's regression-test documentation reads (createRegressionTestDocumentation).
  - VariableGroups: <Group name=...> lists of variables (variablegroups.tex).

Each spec has the shape of schema.describeNode, so the GUI treats them like any other node.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# the manual's type words -> Studio's input types
_TYPES = (('comma separated', 'StringListType'), ('integer', 'IntegerType'), ('boolean', 'BoolType'),
          ('float', 'FloatType'), ('string', 'StringType'))
_REQUIRED = {'WorkingDir', 'Sequence'}
# shown first, in this order (the rest follow alphabetically)
_FIRST = ('WorkingDir', 'Sequence', 'batchSize', 'JobName', 'internalParallel', 'parallelMethod', 'globalSeed',
          'NumThreads', 'NumMPI', 'mode', 'maxQueueSize')


def _node(name, description='', contentType='StringType', minOccurs=0, maxOccurs=1, attributes=(), children=()):
  """
    @ In, name, str, tag
    @ In, description, str, optional, Markdown-ready text
    @ In, contentType, str or None, optional, Studio input type name
    @ In, minOccurs, int, optional, least occurrences
    @ In, maxOccurs, int or None, optional, most occurrences (None = unbounded)
    @ In, attributes, tuple, optional, attribute dicts
    @ In, children, tuple, optional, child node dicts
    @ Out, node, dict, a node in schema.describeNode's shape
  """
  return {'name': name, 'description': description, 'strict': True, 'ordered': False,
          'contentType': {'type': contentType, 'xmlType': None, 'enum': None},
          'attributes': list(attributes), 'children': list(children), 'minOccurs': minOccurs, 'maxOccurs': maxOccurs}


def _readerTags():
  """
    @ In, None
    @ Out, tags, list, every RunInfo child tag Simulation.__readRunInfo handles
  """
  source = (ROOT / 'ravenframework' / 'Simulation.py').read_text()
  start = source.find('def __readRunInfo')
  end = source.find('\n  def ', start + 1)
  body = source[start:end if end > 0 else None]
  return sorted(set(re.findall(r"element\.tag\s*==\s*'(\w+)'", body)))


def _manualItems(texFile):
  """
    Each "\\item \\xmlNode{X}, \\xmlDesc{type, required/optional field}, text" of a manual section.
    @ In, texFile, str, file name under doc/user_manual
    @ Out, items, dict, tag -> (type words, required, LaTeX text)
  """
  path = ROOT / 'doc' / 'user_manual' / texFile
  if not path.is_file():
    return {}
  text = re.sub(r'(?m)^\s*%.*$', '', path.read_text(errors='ignore'))
  items = {}
  for m in re.finditer(r'\\item\s*\\xmlNode\{(\w+)\}\s*,?\s*\\xmlDesc\{([^}]*)\}\s*[,.]?(.*?)(?=\\item\s*\\xmlNode\{|\\end\{itemize\}|\Z)', text, re.S):
    tag, desc, body = m.group(1), m.group(2), m.group(3)
    items.setdefault(tag, (desc.lower(), 'required' in desc.lower(), body.strip()))
  return items


def _typeOf(words):
  """
    @ In, words, str, the manual's \\xmlDesc text (e.g. "integer, optional field")
    @ Out, type, str, Studio input type name
  """
  return next((t for key, t in _TYPES if key in words), 'StringType')


def runInfoSpec(toMarkdown):
  """
    @ In, toMarkdown, function, LaTeX -> Markdown (docs.toMarkdown)
    @ Out, node, dict, RunInfo with every setting RAVEN reads
  """
  manual = _manualItems('runInfo.tex')
  tags = _readerTags()
  order = [t for t in _FIRST if t in tags] + sorted((t for t in tags if t not in _FIRST), key=str.lower)
  children = []
  for tag in order:
    words, required, body = manual.get(tag, ('', False, ''))
    children.append(_node(tag, body, _typeOf(words), 1 if (required or tag in _REQUIRED) else 0, 1))
  return _node('RunInfo', 'Settings of the whole run: where results go (WorkingDir), which steps run and in what order '
               '(Sequence), and how runs are parallelized.', None, 1, 1, children=children)


def testInfoSpec():
  """
    @ In, None
    @ Out, node, dict, TestInfo (regression-test metadata; RAVEN itself ignores it)
  """
  fields = (('name', 'Test name, usually the path of the test under tests/.', 1),
            ('author', 'Who wrote the test.', 1),
            ('created', 'Date the test was created (YYYY-MM-DD).', 1),
            ('classesTested', 'RAVEN classes the test exercises, e.g. Samplers.MonteCarlo, Models.ExternalModel.', 1),
            ('description', 'What the test checks and why.', 1),
            ('analytic', 'For analytic tests: the expected values and how they are derived.', 0),
            ('requirements', 'Requirement ids the test covers (SQA).', 0))
  revisions = _node('revisions', 'Changes to the test, one revision each.', None, 0, 1, children=[
    _node('revision', 'One change.', 'StringType', 0, None, attributes=[
      {'name': 'author', 'required': True, 'description': 'Who changed it.', 'type': 'StringType', 'xmlType': None, 'enum': None, 'default': None},
      {'name': 'date', 'required': True, 'description': 'When (YYYY-MM-DD).', 'type': 'StringType', 'xmlType': None, 'enum': None, 'default': None}])])
  children = [_node(n, d, 'StringType', m, 1) for n, d, m in fields]
  return _node('TestInfo', 'Metadata of a regression test (read by the test documentation tools; RAVEN ignores it '
               'when running).', None, 0, 1, children=children[:5] + [revisions] + children[5:])


def variableGroupsSpec(toMarkdown):
  """
    @ In, toMarkdown, function, LaTeX -> Markdown
    @ Out, node, dict, VariableGroups with its <Group> entries
  """
  path = ROOT / 'doc' / 'user_manual' / 'variablegroups.tex'
  intro = ''
  if path.is_file():
    text = path.read_text(errors='ignore')
    m = re.search(r'The \\xmlNode\{VariableGroups\} block(.*?)\n\s*\n', text, re.S)
    intro = ('The \\xmlNode{VariableGroups} block' + m.group(1)) if m else ''
  group = _node('Group', 'A named list of variables, usable anywhere a variable list is (DataObject inputs and '
                'outputs, sampler variables...). Its text is a comma-separated list of variable or group names.',
                'StringListType', 0, None, attributes=[
                  {'name': 'name', 'required': True, 'description': 'Name other nodes use to refer to the group.',
                   'type': 'StringType', 'xmlType': None, 'enum': None, 'default': None}])
  return _node('VariableGroups', intro or 'Named groups of variables, for convenience.', None, 0, 1, children=[group])


def specs(toMarkdown):
  """
    @ In, toMarkdown, function, LaTeX -> Markdown
    @ Out, specs, dict, block name -> node
  """
  return {'RunInfo': runInfoSpec(toMarkdown), 'TestInfo': testInfoSpec(), 'VariableGroups': variableGroupsSpec(toMarkdown)}

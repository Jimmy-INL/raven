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
  Base class for workflow templates: complete RAVEN studies (uncertainty quantification, sensitivity,
  surrogate training, optimization, ...) built from a short list of answers.

  A workflow template is a RAVEN input Template (InputTemplates/TemplateBaseClass.py) with
    - a skeleton deck next to its module, holding the fixed structure of the study;
    - a form: the fields the user answers, each {name, label, kind, default, help, required, ...};
    - createWorkflow(**values), which fills the skeleton with the answers.
  The form is plain data, so a GUI, an editor or a script can ask the same questions.

  Field kinds and their values:
    model      {'file': path of a Python module with run(raven, inputs), relative to the deck folder}
    variables  [{'name', 'distribution', 'params': {parameter: value}}], see DISTRIBUTIONS
    bounds     [{'name', 'lower', 'upper', 'initial'}] (optimization variables)
    constants  [{'name', 'value'}] (inputs the model needs but that are not varied)
    names      [str] (e.g. the model outputs)
    int, float, text, bool
    choice     one of the field's 'choices' ({'value', 'label'})

  The templates were seeded from the analysis types of POEM (idaholab/POEM, Apache-2.0) and from
  RAVEN's user-guide decks.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import copy
import posixpath
import re

from ...utils import xmlUtils
from ..TemplateBaseClass import Template

# distributions a variable can take, with their parameters as (RAVEN node, label, default)
DISTRIBUTIONS = {
  'Uniform': [('lowerBound', 'Lower bound', 0.0), ('upperBound', 'Upper bound', 1.0)],
  'Normal': [('mean', 'Mean', 0.0), ('sigma', 'Standard deviation', 1.0)],
  'Triangular': [('min', 'Minimum', 0.0), ('apex', 'Mode', 0.5), ('max', 'Maximum', 1.0)],
  'LogNormal': [('mean', 'Mean of ln(x)', 0.0), ('sigma', 'Standard deviation of ln(x)', 1.0)],
}

FIELD_KINDS = ('model', 'data', 'variables', 'bounds', 'constants', 'names', 'int', 'float', 'text', 'bool', 'choice')
NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


class WorkflowInputError(ValueError):
  """ An answer the workflow cannot use; `field` names the form field. """
  def __init__(self, field, message):
    """
      @ In, field, str, name of the form field
      @ In, message, str, what is wrong and how to fix it
      @ Out, None
    """
    super().__init__(f'{field}: {message}')
    self.field = field
    self.message = message


def field(name, label, kind, default=None, help='', required=True, **extra):
  """
    One form field.
    @ In, name, str, key of the answer in createWorkflow's keyword arguments
    @ In, label, str, short label for the form
    @ In, kind, str, one of FIELD_KINDS
    @ In, default, object, optional, value used when the answer is missing
    @ In, help, str, optional, one or two sentences shown with the field
    @ In, required, bool, optional, whether an answer is needed
    @ In, extra, dict, optional, kind-specific keys (choices, min, max, distributions; source: the name
      of another field whose values a GUI can offer, e.g. the objective among the outputs)
    @ Out, spec, dict, the field
  """
  assert kind in FIELD_KINDS, kind
  spec = {'name': name, 'label': label, 'kind': kind, 'default': default, 'help': help, 'required': required}
  spec.update(extra)
  return spec


class WorkflowTemplate(Template):
  """ A complete RAVEN study built from a short form. """
  wid = None          # identifier, e.g. 'monteCarloUQ'
  title = ''          # gallery title
  category = ''       # gallery section
  summary = ''        # one line for the gallery card
  description = ''    # a few sentences: what the study does and what it writes
  steps = ()          # the steps it runs, in order, for the card
  skeleton = None     # skeleton deck next to the module

  @classmethod
  def fields(cls):
    """
      The form of this workflow.
      @ In, None
      @ Out, fields, list, field specs (see `field`)
    """
    return []

  @classmethod
  def info(cls):
    """
      Catalog entry: everything a GUI needs to show and ask for this workflow.
      @ In, None
      @ Out, info, dict, JSON-serializable description
    """
    return {'id': cls.wid, 'title': cls.title, 'category': cls.category, 'summary': cls.summary,
            'description': cls.description, 'steps': list(cls.steps), 'fields': cls.fields(),
            'distributions': {name: [{'name': p, 'label': lab, 'default': d} for p, lab, d in params]
                              for name, params in DISTRIBUTIONS.items()}}

  def __init__(self):
    """
      Constructor: loads the skeleton deck.
      @ In, None
      @ Out, None
    """
    super().__init__()
    self.loadTemplate(self.skeleton, '.')

  def build(self, values):
    """
      The deck for these answers.
      @ In, values, dict, answers keyed by field name (missing ones take their default)
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    return self.createWorkflow(**self.resolve(values))

  def buildXML(self, values):
    """
      The deck for these answers, as RAVEN input text.
      @ In, values, dict, answers keyed by field name
      @ Out, xml, str, the RAVEN input
    """
    return xmlUtils.prettify(self.build(values), startingTabs=0, addRavenNewlines=True)

  def createWorkflow(self, **kwargs):
    """
      Fills the skeleton; overloaded by each workflow.
      @ In, kwargs, dict, resolved answers
      @ Out, deck, xml.etree.ElementTree.Element, modified copy of the skeleton
    """
    return Template.createWorkflow(self, **kwargs)

  ##########
  # ANSWERS #
  ##########
  @classmethod
  def resolve(cls, values):
    """
      Checks the answers against the form, fills defaults and converts types.
      @ In, values, dict, answers keyed by field name
      @ Out, resolved, dict, answers ready for createWorkflow
    """
    values = dict(values or {})
    resolved = {}
    for spec in cls.fields():
      name = spec['name']
      value = values.pop(name, None)
      if value is None or value == '' or value == []:
        value = copy.deepcopy(spec['default'])
      if value is None or value == '' or value == []:
        if spec['required']:
          raise WorkflowInputError(name, f'"{spec["label"]}" is required.')
        resolved[name] = value
        continue
      resolved[name] = cls._convert(spec, value)
    if values:
      raise WorkflowInputError(sorted(values)[0], f'is not a field of the "{cls.title}" workflow.')
    pivot = resolved.get('pivot')
    if pivot:
      cls._checkName('pivot', pivot)
      if pivot in [v['name'] for v in resolved.get('variables') or []]:
        raise WorkflowInputError('pivot', f'"{pivot}" is an input; the time variable is the index the '
                                          'outputs are given over.')
      # the model sets the time like an output (a model scan lists it there); it is the outputs' index
      if pivot in (resolved.get('outputs') or []):
        resolved['outputs'] = [o for o in resolved['outputs'] if o != pivot]
        if not resolved['outputs']:
          raise WorkflowInputError('outputs', f'besides the time variable "{pivot}", give at least one output.')
    return resolved

  @classmethod
  def _convert(cls, spec, value):
    """
      One answer, checked and converted to the type its kind needs.
      @ In, spec, dict, the field
      @ In, value, object, the answer
      @ Out, value, object, the converted answer
    """
    name, kind = spec['name'], spec['kind']
    try:
      if kind == 'int':
        value = int(value)
      elif kind == 'float':
        value = float(value)
      elif kind == 'bool':
        value = value if isinstance(value, bool) else str(value).strip().lower() in ('true', '1', 'yes', 'on')
      elif kind == 'text':
        value = str(value).strip()
    except (TypeError, ValueError):
      raise WorkflowInputError(name, f'"{value}" is not a valid {kind}.')
    if kind in ('int', 'float'):
      if 'min' in spec and value < spec['min']:
        raise WorkflowInputError(name, f'must be at least {spec["min"]}; got {value}.')
      if 'max' in spec and value > spec['max']:
        raise WorkflowInputError(name, f'must be at most {spec["max"]}; got {value}.')
    elif kind == 'choice':
      allowed = [c['value'] for c in spec['choices']]
      if value not in allowed:
        raise WorkflowInputError(name, f'"{value}" is not one of {", ".join(allowed)}.')
    elif kind == 'model':
      if isinstance(value, str):
        value = {'file': value}
      if not str(value.get('file', '')).strip():
        raise WorkflowInputError(name, 'give the Python file of the model (it defines run(raven, inputs)).')
      value = {'file': str(value['file']).strip()}
    elif kind == 'data':
      value = str(value.get('file', '') if isinstance(value, dict) else value).strip()
      if not value:
        raise WorkflowInputError(name, 'give the CSV file of the data (a header row of variable names, then one row per run).')
    elif kind == 'names':
      value = cls._names(name, value)
    elif kind == 'variables':
      value = cls._variables(name, value, spec.get('distributions', list(DISTRIBUTIONS)))
    elif kind == 'bounds':
      value = cls._bounds(name, value)
    elif kind == 'constants':
      value = [{'name': cls._checkName(name, c['name']), 'value': float(c['value'])} for c in value]
    return value

  @staticmethod
  def _checkName(field, name):
    """
      @ In, field, str, form field the name belongs to
      @ In, name, str, a RAVEN variable name
      @ Out, name, str, the stripped name
    """
    name = str(name).strip()
    if not NAME.match(name):
      raise WorkflowInputError(field, f'"{name}" is not a valid variable name (letters, digits and _, '
                                      f'not starting with a digit).')
    return name

  @classmethod
  def _names(cls, field, value):
    """
      @ In, field, str, form field
      @ In, value, list or str, names (a comma-separated string is accepted)
      @ Out, names, list, the names
    """
    if isinstance(value, str):
      value = [v for v in re.split(r'[,\s]+', value) if v]
    names = [cls._checkName(field, v) for v in value]
    if len(set(names)) != len(names):
      raise WorkflowInputError(field, 'names must be unique.')
    return names

  @classmethod
  def _variables(cls, field, value, allowed):
    """
      @ In, field, str, form field
      @ In, value, list, variables {'name', 'distribution', 'params'}
      @ In, allowed, list, distribution names this workflow accepts
      @ Out, variables, list, checked variables with float parameters
    """
    out = []
    for var in value:
      name = cls._checkName(field, var.get('name', ''))
      dist = var.get('distribution', 'Uniform')
      if dist not in allowed:
        raise WorkflowInputError(field, f'{name}: distribution "{dist}" is not one of {", ".join(allowed)}.')
      params = {}
      for param, label, default in DISTRIBUTIONS[dist]:
        raw = (var.get('params') or {}).get(param, default)
        try:
          params[param] = float(raw)
        except (TypeError, ValueError):
          raise WorkflowInputError(field, f'{name}: {label.lower()} "{raw}" is not a number.')
      if dist == 'Uniform' and not params['lowerBound'] < params['upperBound']:
        raise WorkflowInputError(field, f'{name}: the lower bound must be below the upper bound.')
      if dist in ('Normal', 'LogNormal') and not params['sigma'] > 0:
        raise WorkflowInputError(field, f'{name}: the standard deviation must be positive.')
      if dist == 'Triangular' and not params['min'] <= params['apex'] <= params['max'] or \
         dist == 'Triangular' and params['min'] == params['max']:
        raise WorkflowInputError(field, f'{name}: needs minimum <= mode <= maximum, with minimum < maximum.')
      out.append({'name': name, 'distribution': dist, 'params': params})
    if not out:
      raise WorkflowInputError(field, 'add at least one variable.')
    if len({v['name'] for v in out}) != len(out):
      raise WorkflowInputError(field, 'variable names must be unique.')
    return out

  @classmethod
  def _bounds(cls, field, value):
    """
      @ In, field, str, form field
      @ In, value, list, variables {'name', 'lower', 'upper', 'initial'}
      @ Out, bounds, list, checked variables with float values
    """
    out = []
    for var in value:
      name = cls._checkName(field, var.get('name', ''))
      try:
        lower, upper = float(var['lower']), float(var['upper'])
        initial = float(var['initial']) if var.get('initial') not in (None, '') else 0.5 * (lower + upper)
      except (KeyError, TypeError, ValueError):
        raise WorkflowInputError(field, f'{name}: lower, upper and initial must be numbers.')
      if not lower < upper:
        raise WorkflowInputError(field, f'{name}: the lower bound must be below the upper bound.')
      if not lower <= initial <= upper:
        raise WorkflowInputError(field, f'{name}: the initial value {initial} is outside [{lower}, {upper}].')
      out.append({'name': name, 'lower': lower, 'upper': upper, 'initial': initial})
    if not out:
      raise WorkflowInputError(field, 'add at least one variable.')
    return out

  ###########################
  # DECK CONSTRUCTION HELPERS #
  ###########################
  @staticmethod
  def _num(value):
    """
      @ In, value, float, a number
      @ Out, text, str, short text for the deck (no trailing .0 on integers)
    """
    return str(int(value)) if float(value).is_integer() else repr(float(value))

  @staticmethod
  def _modelPath(modelFile, workingDir):
    """
      RAVEN resolves ModuleToLoad against the working directory; the form gives it relative to the
      deck folder.
      @ In, modelFile, str, model file relative to the deck folder (or absolute)
      @ In, workingDir, str, the deck's WorkingDir, relative to the deck folder
      @ Out, path, str, the model file relative to the working directory, without the .py suffix
    """
    return WorkflowTemplate._relPath(modelFile[:-3] if modelFile.endswith('.py') else modelFile, workingDir)

  @staticmethod
  def _relPath(path, workingDir):
    """
      RAVEN resolves model modules and Files against the working directory; the form gives paths
      relative to the deck folder.
      @ In, path, str, a path relative to the deck folder (or absolute)
      @ In, workingDir, str, the deck's WorkingDir, relative to the deck folder
      @ Out, path, str, the same file relative to the working directory
    """
    if posixpath.isabs(path) or re.match(r'^[A-Za-z]:[\\/]', path):
      return path
    return posixpath.relpath(posixpath.normpath(path), posixpath.normpath(workingDir or '.'))

  @staticmethod
  def _setList(node, items):
    """
      @ In, node, xml.etree.ElementTree.Element, node whose text is a comma-separated list
      @ In, items, list, entries
      @ Out, None
    """
    node.text = ', '.join(items)

  def _setModel(self, deck, model, inputs, outputs, workingDir):
    """
      Points the skeleton's ExternalModel at the user's module.
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, model, dict, {'file'}
      @ In, inputs, list, model inputs (varied variables and constants)
      @ In, outputs, list, model outputs
      @ In, workingDir, str, the deck's WorkingDir
      @ Out, None
    """
    ext = deck.find('Models').find('ExternalModel')
    ext.set('ModuleToLoad', self._modelPath(model['file'], workingDir))
    self._setList(ext.find('inputs'), inputs)
    self._setList(ext.find('outputs'), outputs)

  def _addDistributions(self, deck, variables):
    """
      One distribution per variable, named <variable>_dist.
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, variables, list, resolved variables
      @ Out, None
    """
    dists = deck.find('Distributions')
    for var in variables:
      node = xmlUtils.newNode(var['distribution'], attrib={'name': f'{var["name"]}_dist'})
      for param, value in var['params'].items():
        node.append(xmlUtils.newNode(param, text=self._num(value)))
      dists.append(node)

  def _addSamplerVariables(self, sampler, variables, grid=None):
    """
      The sampled variables of a sampler, each with its distribution (and an optional grid node).
      @ In, sampler, xml.etree.ElementTree.Element, the sampler node
      @ In, variables, list, resolved variables
      @ In, grid, dict, optional, attributes and text of a <grid> node per variable
      @ Out, None
    """
    for var in variables:
      node = xmlUtils.newNode('variable', attrib={'name': var['name']})
      node.append(xmlUtils.newNode('distribution', text=f'{var["name"]}_dist'))
      if grid is not None:
        node.append(xmlUtils.newNode('grid', attrib=grid['attrib'], text=grid['text']))
      sampler.append(node)

  def _addSampler(self, deck, name, method, variables, constants, samples, seed):
    """
      A forward sampler: Monte Carlo (random) or Latin hypercube (Stratified, one stratum per sample in
      the CDF of every variable).
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, name, str, sampler name
      @ In, method, str, 'MonteCarlo' or 'LHS'
      @ In, variables, list, resolved variables
      @ In, constants, list, resolved constants (may be None)
      @ In, samples, int, number of samples
      @ In, seed, int, random seed
      @ Out, samplerType, str, the RAVEN sampler type, for the step's <Sampler type=...>
    """
    samplerType = 'MonteCarlo' if method == 'MonteCarlo' else 'Stratified'
    sampler = xmlUtils.newNode(samplerType, attrib={'name': name})
    init = xmlUtils.newNode('samplerInit')
    if samplerType == 'MonteCarlo':
      init.append(xmlUtils.newNode('limit', text=str(samples)))
    init.append(xmlUtils.newNode('initialSeed', text=str(seed)))
    sampler.append(init)
    grid = None if samplerType == 'MonteCarlo' else \
           {'attrib': {'type': 'CDF', 'construction': 'equal', 'steps': str(samples)}, 'text': '0 1'}
    self._addSamplerVariables(sampler, variables, grid)
    self._addConstants(sampler, constants)
    deck.find('Samplers').append(sampler)
    return samplerType

  @staticmethod
  def _setStepSampler(deck, step, name, samplerType):
    """
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, step, str, MultiRun step name
      @ In, name, str, sampler name
      @ In, samplerType, str, RAVEN sampler type
      @ Out, None
    """
    node = deck.find(f"Steps/MultiRun[@name='{step}']/Sampler")
    node.text = name
    node.set('type', samplerType)

  def _addConstants(self, sampler, constants):
    """
      @ In, sampler, xml.etree.ElementTree.Element, the sampler or optimizer node
      @ In, constants, list, resolved constants (may be None)
      @ Out, None
    """
    for const in constants or []:
      sampler.append(xmlUtils.newNode('constant', attrib={'name': const['name']}, text=self._num(const['value'])))

  def _makeTimeDependent(self, deck, pivot, histories, postProcessors):
    """
      Makes the outputs histories over a pivot (time): the model also sets the pivot, the given PointSets
      become HistorySets over it, and the postprocessors compute their statistics at each of its values.
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, pivot, str, the pivot variable the model sets (e.g. time)
      @ In, histories, list, names of the PointSets that become HistorySets
      @ In, postProcessors, list, names of the BasicStatistics postprocessors
      @ Out, None
    """
    outputs = deck.find('Models/ExternalModel/outputs')
    self._setList(outputs, [n.strip() for n in (outputs.text or '').split(',') if n.strip()] + [pivot])
    for name in histories:
      node = deck.find(f"DataObjects/PointSet[@name='{name}']")
      node.tag = 'HistorySet'
      options = xmlUtils.newNode('options')
      options.append(xmlUtils.newNode('pivotParameter', text=pivot))
      node.append(options)
    for node in deck.iter():
      if node.get('class') == 'DataObjects' and node.get('type') == 'PointSet' and (node.text or '').strip() in histories:
        node.set('type', 'HistorySet')
    for name in postProcessors:
      deck.find(f"Models/PostProcessor[@name='{name}']").insert(0, xmlUtils.newNode('pivotParameter', text=pivot))

  def _addPlots(self, deck, plots):
    """
      Plots of the results, written as PNG files (one per plot) by a last step, "plot".
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, plots, list, (name, title, panels[, overlay]): name is also the file name; panels is a list of
        dicts with 'type' (scatter, line, histogram, ...), 'x' and optionally 'y' (as <data object>|<Input
        or Output>|<variable>), 'xlabel', 'ylabel', and optionally 'nodes' (other GeneralPlot nodes, e.g.
        {'colorMap': ...}; a dict value makes nested nodes), and 'at' (a grid cell shared with other
        panels, drawn on the same axes). Panels are laid out in a grid of up to three columns, or all
        drawn on the same axes when overlay is True. RAVEN takes x and y of one panel from one data object.
      @ Out, None
    """
    if not plots:
      return
    kinds = {node.get('name'): node.tag for node in deck.find('DataObjects')}
    sources = []
    outStreams = deck.find('OutStreams')
    for name, title, panels, *rest in plots:
      overlay = bool(rest and rest[0])
      cells = [panel.get('at', k) for k, panel in enumerate(panels)]
      grid = len(set(cells)) > 1 and not overlay
      # the entity is <name>Plot (a Print may already be called <name>); the file is <name>.png
      plot = xmlUtils.newNode('Plot', attrib={'name': f'{name}Plot', 'subType': 'GeneralPlot', 'overwrite': 'True'})
      settings = xmlUtils.newNode('plotSettings')
      cols = min(3, len(set(cells)))
      rows = -(-len(set(cells)) // cols)
      if grid:   # RAVEN's grid is rows x columns, and a gridLocation's x is the row
        settings.append(xmlUtils.newNode('gridSpace', text=f'{rows} {cols}'))
      for k, panel in enumerate(panels):
        node = xmlUtils.newNode('plot')
        node.append(xmlUtils.newNode('type', text=panel['type']))
        for axis in ('x', 'y'):
          if axis in panel:
            node.append(xmlUtils.newNode(axis, text=panel[axis]))
            source = panel[axis].split('|')[0]
            if source not in sources:
              sources.append(source)
        for tag, text in panel.get('nodes', {}).items():
          child = xmlUtils.newNode(tag, text=None if isinstance(text, dict) else str(text))
          for sub, subText in (text.items() if isinstance(text, dict) else []):
            child.append(xmlUtils.newNode(sub, text=str(subText)))
          node.append(child)
        if grid:
          where = xmlUtils.newNode('gridLocation')
          where.append(xmlUtils.newNode('x', text=str(cells[k] // cols)))
          where.append(xmlUtils.newNode('y', text=str(cells[k] % cols)))
          node.append(where)
        # RAVEN reads the axis labels from each grid panel, but from plotSettings for a single set of axes
        for axis in ('xlabel', 'ylabel'):
          if panel.get(axis):
            (node if grid else settings).append(xmlUtils.newNode(axis, text=panel[axis]))
        settings.append(node)
      plot.append(settings)
      actions = xmlUtils.newNode('actions')
      actions.append(xmlUtils.newNode('how', text='png'))
      # RAVEN puts a title over one panel of a grid, across its neighbours (and titles a grid with the
      # entity name when none is given): grids get a blank one
      heading = xmlUtils.newNode('title')
      heading.append(xmlUtils.newNode('text', text=' ' if grid else title))
      actions.append(heading)
      plot.append(actions)
      plot.append(xmlUtils.newNode('filename', text=name))
      outStreams.append(plot)
    step = xmlUtils.newNode('IOStep', attrib={'name': 'plot'})
    for source in sources:
      step.append(xmlUtils.newNode('Input', attrib={'class': 'DataObjects', 'type': kinds.get(source, 'PointSet')},
                                   text=source))
    for name, *_ in plots:
      step.append(xmlUtils.newNode('Output', attrib={'class': 'OutStreams', 'type': 'Plot'}, text=f'{name}Plot'))
    deck.find('Steps').append(step)
    sequence = deck.find('RunInfo/Sequence')
    sequence.text = f'{sequence.text.strip()}, plot'

  @staticmethod
  def _setGroup(deck, name, items):
    """
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, name, str, the VariableGroups/Group name
      @ In, items, list, its variables
      @ Out, None
    """
    group = deck.find(f"VariableGroups/Group[@name='{name}']")
    group.text = ', '.join(items)

  @staticmethod
  def _setText(deck, path, text):
    """
      @ In, deck, xml.etree.ElementTree.Element, the deck
      @ In, path, str, ElementTree path of the node
      @ In, text, object, its new text
      @ Out, None
    """
    deck.find(path).text = str(text)

  # common fields
  @staticmethod
  def modelField():
    """
      @ In, None
      @ Out, spec, dict, the model field
    """
    return field('model', 'Model', 'model',
                 help='A Python file next to the deck that defines run(raven, inputs): it reads the inputs '
                      'as raven.<name> and sets each output as raven.<name>.')

  @staticmethod
  def dataField():
    """
      @ In, None
      @ Out, spec, dict, the data field
    """
    return field('data', 'Data', 'data',
                 help='A CSV file next to the deck: a header row of variable names, then one row per run.')

  @staticmethod
  def outputsField(default=None):
    """
      @ In, default, list, optional, default output names
      @ Out, spec, dict, the outputs field
    """
    return field('outputs', 'Model outputs', 'names', default=default,
                 help='The names the model sets on raven; these are the quantities of interest.')

  @staticmethod
  def constantsField():
    """
      @ In, None
      @ Out, spec, dict, the constants field
    """
    return field('constants', 'Fixed inputs', 'constants', default=[], required=False,
                 help='Inputs the model reads but that stay fixed in every run.')

  @staticmethod
  def workingDirField(default):
    """
      @ In, default, str, default working directory
      @ Out, spec, dict, the working directory field
    """
    return field('workingDir', 'Results folder', 'text', default=default,
                 help='Folder, next to the deck, where RAVEN writes the runs and results.')

  @staticmethod
  def pivotField():
    """
      @ In, None
      @ Out, spec, dict, the time-variable field of the workflows that accept history outputs
    """
    return field('pivot', 'Time variable', 'text', default='', required=False,
                 help='Leave empty when each output is one number. When the outputs are histories, the name '
                      'of the array the model sets for their time (e.g. time, the same in every run); the '
                      'statistics are then computed at each time. Every output must then be an array as long '
                      'as the time: leave out the outputs that are single numbers.')

  @staticmethod
  def seedField():
    """
      @ In, None
      @ Out, spec, dict, the seed field
    """
    return field('seed', 'Random seed', 'int', default=42, min=0,
                 help='The same seed gives the same samples, so the study can be repeated.')

  @staticmethod
  def samplingField(default='MonteCarlo', name='sampling', label='Sampling method'):
    """
      @ In, default, str, optional, 'MonteCarlo' or 'LHS'
      @ In, name, str, optional, field name
      @ In, label, str, optional, field label
      @ Out, spec, dict, the sampling-method field
    """
    return field(name, label, 'choice', default=default,
                 choices=[{'value': 'MonteCarlo', 'label': 'Monte Carlo (random)'},
                          {'value': 'LHS', 'label': 'Latin hypercube (stratified)'}],
                 help='Latin hypercube covers each input range more evenly with the same number of runs.')

  @staticmethod
  def batchField():
    """
      @ In, None
      @ Out, spec, dict, the batch size field
    """
    return field('batchSize', 'Parallel runs', 'int', default=1, min=1,
                 help='How many model runs RAVEN starts at once.')

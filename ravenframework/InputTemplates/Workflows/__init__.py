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
  Workflow templates: complete RAVEN studies built from a short form (see WorkflowTemplate.py).

    from ravenframework.InputTemplates import Workflows
    Workflows.catalog()                                  # what can be built, with each form
    xml = Workflows.buildXML('monteCarloUQ', answers)    # the deck for the answers

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from .WorkflowTemplate import WorkflowTemplate, WorkflowInputError, DISTRIBUTIONS
from .UncertaintyPropagation import UncertaintyPropagation
from .Sensitivity import Sensitivity
from .DesignOfExperiments import DesignOfExperiments
from .SurrogateTraining import SurrogateTraining
from .SurrogateFromData import SurrogateFromData
from .SparseGridCollocation import SparseGridCollocation
from .Optimization import Optimization
from .GeneticAlgorithm import GeneticAlgorithm
from .BayesianOptimization import BayesianOptimization
from .Clustering import Clustering

# gallery order
WORKFLOWS = {cls.wid: cls for cls in (UncertaintyPropagation, Sensitivity, DesignOfExperiments,
                                      SurrogateTraining, SurrogateFromData, SparseGridCollocation,
                                      Optimization, GeneticAlgorithm, BayesianOptimization, Clustering)}


def catalog():
  """
    @ In, None
    @ Out, catalog, list, info() of every workflow, in gallery order
  """
  return [cls.info() for cls in WORKFLOWS.values()]


def get(wid):
  """
    @ In, wid, str, workflow id
    @ Out, cls, type, the workflow template class
  """
  if wid not in WORKFLOWS:
    raise KeyError(f'Unknown workflow "{wid}". Known: {", ".join(WORKFLOWS)}.')
  return WORKFLOWS[wid]


def build(wid, values):
  """
    @ In, wid, str, workflow id
    @ In, values, dict, answers keyed by field name
    @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
  """
  return get(wid)().build(values)


def buildXML(wid, values):
  """
    @ In, wid, str, workflow id
    @ In, values, dict, answers keyed by field name
    @ Out, xml, str, the RAVEN input
  """
  return get(wid)().buildXML(values)

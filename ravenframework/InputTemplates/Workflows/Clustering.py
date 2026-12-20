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
  Workflow template: cluster the rows of a dataset (k-means or a Gaussian mixture).

  @author: Mohammad Abdo (@Jimmy-INL)
"""
from ...utils import xmlUtils
from .WorkflowTemplate import WorkflowTemplate, field

# method -> (SKLtype, the node naming the number of clusters, fixed options)
METHODS = {
  'KMeans': ('cluster|KMeans', 'n_clusters', {'init': 'k-means++', 'n_init': '10'}),
  'GaussianMixture': ('mixture|GMM', 'n_components', {'covariance_type': 'full', 'init_params': 'kmeans'}),
}


class Clustering(WorkflowTemplate):
  """ Clustering of the rows of a CSV by k-means or a Gaussian mixture. """
  wid = 'clustering'
  title = 'Cluster a dataset'
  category = 'Data analysis'
  summary = 'Group the rows of a CSV into clusters and report the cluster centers.'
  description = ('Loads a CSV, standardizes the chosen columns (zero mean, unit variance) and groups the rows '
                 'into the given number of clusters: k-means (round clusters of similar size) or a Gaussian '
                 'mixture (elliptical clusters of any size; also reports each cluster\'s covariance). Writes '
                 'clusters.csv (each row with its cluster) and centers.csv (one row per cluster, in the '
                 'data\'s units).')
  steps = ('load', 'cluster', 'writeData')
  skeleton = 'clustering.xml'

  @classmethod
  def fields(cls):
    """
      @ In, None
      @ Out, fields, list, field specs
    """
    return [cls.dataField(),
            field('features', 'Columns', 'names', help='The CSV columns the rows are compared on.'),
            field('method', 'Method', 'choice', default='KMeans',
                  choices=[{'value': 'KMeans', 'label': 'k-means'},
                           {'value': 'GaussianMixture', 'label': 'Gaussian mixture'}]),
            field('clusters', 'Clusters', 'int', default=3, min=2, help='The number of clusters to find.'),
            cls.seedField(), cls.workingDirField('clustering')]

  def createWorkflow(self, data=None, features=None, method='KMeans', clusters=3, seed=42,
                     workingDir='clustering', **kwargs):
    """
      @ In, data, str, CSV file relative to the deck folder
      @ In, features, list, columns to cluster on
      @ In, method, str, 'KMeans' or 'GaussianMixture'
      @ In, clusters, int, number of clusters
      @ In, seed, int, random seed
      @ In, workingDir, str, results folder
      @ Out, deck, xml.etree.ElementTree.Element, the RAVEN input
    """
    deck = WorkflowTemplate.createWorkflow(self, **kwargs)
    self._setText(deck, 'RunInfo/WorkingDir', workingDir)
    self._setText(deck, "Files/Input[@name='dataFile']", self._relPath(data, workingDir))
    self._setGroup(deck, 'featureVariables', features)
    # a Gaussian mixture also writes each pair's covariance (cov_<a>_<b>); DataMining adds those columns to
    # the centers itself, so they are not declared
    self._setGroup(deck, 'centerVariables', features)
    sklType, countNode, options = METHODS[method]
    kdd = deck.find('Models/PostProcessor/KDD')
    self._setList(kdd.find('Features'), features)
    self._setText(kdd, 'SKLtype', sklType)
    kdd.append(xmlUtils.newNode(countNode, text=str(clusters)))
    for tag, text in options.items():
      kdd.append(xmlUtils.newNode(tag, text=text))
    kdd.append(xmlUtils.newNode('random_state', text=str(seed)))
    # the rows colored by cluster, with the centers on top
    if len(features) > 1:
      a, b = features[0], features[1]
      panels = [{'type': 'scatter', 'x': f'clusteredData|Input|{a}', 'y': f'clusteredData|Input|{b}', 'xlabel': a,
                 'ylabel': b, 'nodes': {'colorMap': 'clusteredData|Output|cluster', 'cmap': 'tab10'}},
                {'type': 'scatter', 'x': f'centerData|Output|{a}', 'y': f'centerData|Output|{b}',
                 'nodes': {'marker': 'X', 'kwargs': {'color': 'black'}}}]
      self._addPlots(deck, [('clusters', 'Clusters (color) and their centers (X)', panels, True)])
    else:
      panels = [{'type': 'histogram', 'x': f'clusteredData|Input|{features[0]}', 'xlabel': features[0], 'ylabel': 'rows'}]
      self._addPlots(deck, [('clusters', 'Distribution of the column', panels)])
    return deck

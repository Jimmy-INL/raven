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
  Unit tests for the GA mutation operators (shape, bounds, and reproducibility).
"""
import numpy as np
import pytest
import xarray as xr

from ravenframework.Optimizers.mutators import mutators
from ravenframework.utils import randomUtils


class IdentityDistribution:
  def cdf(self, value):
    return float(value)

  def ppf(self, quantile):
    return float(quantile)


@pytest.fixture
def simple_offsprings():
  data = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
  offsprings = xr.DataArray(
    data,
    dims=['chromosome', 'Gene'],
    coords={'chromosome': np.arange(2), 'Gene': ['x1', 'x2', 'x3']},
  )
  dist = {gene: IdentityDistribution() for gene in offsprings.coords['Gene'].values}
  return offsprings, dist


def test_swap_mutator_swaps_selected_locations(simple_offsprings, monkeypatch):
  offsprings, dist = simple_offsprings

  # swapMutator draws one scalar per chromosome (same convention as every other mutator in the
  # module) and swaps that chromosome's genes only when draw <= mutationProb. Feed a per-call
  # sequence so the first chromosome mutates (0.0 <= 0.5) and the second does not (1.0 > 0.5).
  random_draws = iter([0.0, 1.0])

  def fake_random(dim=1, samples=1, keepMatrix=False, engine=None):
    return next(random_draws)

  monkeypatch.setattr(randomUtils, 'random', fake_random)
  mutated = mutators.swapMutator(
    offsprings.copy(deep=True),
    dist,
    locs=[0, 2],
    mutationProb=0.5,
    variables=list(dist.keys()),
  )
  expected = np.array([[0.3, 0.2, 0.1], [0.4, 0.5, 0.6]])
  np.testing.assert_allclose(mutated.values, expected)


def test_scramble_mutator_uses_random_permutation(simple_offsprings, monkeypatch):
  offsprings, dist = simple_offsprings

  random_calls = iter([0.0, 1.0])

  def fake_random(dim=1, samples=1, keepMatrix=False, engine=None):
    try:
      return next(random_calls)
    except StopIteration:
      return 1.0

  def fake_permutation(values, engine=None):
    return list(reversed(values))

  monkeypatch.setattr(randomUtils, 'random', fake_random)
  monkeypatch.setattr(randomUtils, 'randomPermutation', fake_permutation)
  mutated = mutators.scrambleMutator(
    offsprings.copy(deep=True),
    dist,
    locs=[0, 2],
    mutationProb=0.5,
    variables=list(dist.keys()),
  )
  expected = np.array([[0.3, 0.2, 0.1], [0.4, 0.5, 0.6]])
  np.testing.assert_allclose(mutated.values, expected)


def test_bit_flip_mutator_flips_gene_using_cdf(simple_offsprings, monkeypatch):
  offsprings, dist = simple_offsprings
  calls = iter([0, 0])

  def fake_random(dim=1, samples=1, keepMatrix=False, engine=None):
    return 0.0

  def fake_integers(low, high, caller=None, engine=None):
    assert (low, high) == (0, 2)
    return next(calls)

  monkeypatch.setattr(randomUtils, 'random', fake_random)
  monkeypatch.setattr(randomUtils, 'randomIntegers', fake_integers)
  mutated = mutators.bitFlipMutator(
    offsprings.copy(deep=True),
    dist,
    locs=None,
    mutationProb=1.0,
    variables=list(dist.keys()),
  )
  expected = np.array([[0.9, 0.2, 0.3], [0.6, 0.5, 0.6]])
  np.testing.assert_allclose(mutated.values, expected)


def test_bit_flip_mutator_rejects_locs_argument(simple_offsprings):
  offsprings, dist = simple_offsprings
  with pytest.raises(ValueError):
    mutators.bitFlipMutator(
      offsprings.copy(deep=True),
      dist,
      locs=[0, 1],
      mutationProb=1.0,
      variables=list(dist.keys()),
    )

def test_random_mutator_draws_new_values(simple_offsprings, monkeypatch):
  offsprings, dist = simple_offsprings
  rand_values = iter([0.0, 0.15, 0.0, 0.85])
  calls = iter([0, 0])

  def fake_random(dim=1, samples=1, keepMatrix=False, engine=None):
    try:
      return next(rand_values)
    except StopIteration:
      return 1.0

  def fake_integers(low, high, caller=None, engine=None):
    assert (low, high) == (0, 2)
    return next(calls)

  monkeypatch.setattr(randomUtils, 'random', fake_random)
  monkeypatch.setattr(randomUtils, 'randomIntegers', fake_integers)
  mutated = mutators.randomMutator(
    offsprings.copy(deep=True),
    dist,
    locs=None,
    mutationProb=1.0,
    variables=list(dist.keys()),
  )
  expected = np.array([[0.15, 0.2, 0.3], [0.85, 0.5, 0.6]])
  np.testing.assert_allclose(mutated.values, expected)


def test_random_mutator_rejects_locs_argument(simple_offsprings):
  offsprings, dist = simple_offsprings
  with pytest.raises(ValueError):
    mutators.randomMutator(
      offsprings.copy(deep=True),
      dist,
      locs=[0, 1],
      mutationProb=1.0,
      variables=list(dist.keys()),
    )


def test_inversion_mutator_reverses_segment(simple_offsprings, monkeypatch):
  offsprings, dist = simple_offsprings

  def fake_random(dim=1, samples=1, keepMatrix=False, engine=None):
    return 0.0

  monkeypatch.setattr(randomUtils, 'random', fake_random)
  mutated = mutators.inversionMutator(
    offsprings.copy(deep=True),
    dist,
    locs=[0, 2],
    mutationProb=1.0,
    variables=list(dist.keys()),
  )
  expected = np.array([[0.3, 0.2, 0.1], [0.6, 0.5, 0.4]])
  np.testing.assert_allclose(mutated.values, expected)


def test_locations_generator_orders_random_choices(simple_offsprings, monkeypatch):
  offsprings, _ = simple_offsprings

  def fake_choice(array, size=1, replace=True, engine=None):
    return [2, 0]

  monkeypatch.setattr(randomUtils, 'randomChoice', fake_choice)
  loc1, loc2 = mutators.locationsGenerator(offsprings, None)
  assert (loc1, loc2) == (0, 2)



# Regression tests: with no <locs>, swap, scramble and inversion must sample new gene locations for each
# mutated child. They used to sample once per call, so every child mutated in a generation got the same
# locations, which cut mutation diversity.
def _identicalChildren(nChildren=40, nGenes=10):
  """
    nChildren copies of the permutation 1..nGenes, with identity distributions.
    @ In, nChildren, int, number of children
    @ In, nGenes, int, chromosome length
    @ Out, offsprings, xr.DataArray, the children
    @ Out, dist, dict, gene -> IdentityDistribution
  """
  data = np.tile(np.arange(1, nGenes + 1, dtype=float), (nChildren, 1))
  genes = ['x%d' % i for i in range(1, nGenes + 1)]
  offsprings = xr.DataArray(data, dims=['chromosome', 'Gene'],
                            coords={'chromosome': np.arange(nChildren), 'Gene': genes})
  return offsprings, {gene: IdentityDistribution() for gene in genes}


@pytest.mark.parametrize('mutatorName', ['swapMutator', 'inversionMutator'])
def test_mutator_samples_new_locations_for_each_child(mutatorName):
  randomUtils.randomSeed(1234)
  offsprings, dist = _identicalChildren()
  mutator = getattr(mutators, mutatorName)
  mutated = mutator(offsprings.copy(deep=True), dist, locs=None, mutationProb=1.0, variables=list(dist.keys()))
  changedPositions = {tuple(np.flatnonzero(row != offsprings.values[0])) for row in mutated.values}
  # 40 identical children mutated with 10 genes: one shared location pair gives a single pattern
  assert len(changedPositions) > 1, 'every child was mutated at the same locations'
  for row in mutated.values:
    assert sorted(row.tolist()) == list(range(1, 11)), 'mutation broke the permutation'


def test_scramble_mutator_samples_a_new_segment_for_each_child(monkeypatch):
  randomUtils.randomSeed(1234)
  offsprings, dist = _identicalChildren()
  segments = []
  original = mutators.locationsGenerator
  def recording(offspring, locs):
    """
      Record each sampled segment.
      @ In, offspring, xr.DataArray, children
      @ In, locs, list or None, fixed locations
      @ Out, loc1, loc2, int, the segment
    """
    loc1, loc2 = original(offspring, locs)
    segments.append((int(loc1), int(loc2)))
    return loc1, loc2
  monkeypatch.setattr(mutators, 'locationsGenerator', recording)
  mutators.scrambleMutator(offsprings.copy(deep=True), dist, locs=None, mutationProb=1.0, variables=list(dist.keys()))
  assert len(segments) == len(offsprings), 'expected one segment per mutated child'
  assert len(set(segments)) > 1, 'every child was scrambled over the same segment'


@pytest.mark.parametrize('mutatorName', ['swapMutator', 'scrambleMutator', 'inversionMutator'])
def test_mutator_samples_locations_only_for_mutated_children(mutatorName, monkeypatch):
  offsprings, dist = _identicalChildren(nChildren=6)
  calls = []
  original = mutators.locationsGenerator
  def counting(offspring, locs):
    """
      Count calls.
      @ In, offspring, xr.DataArray, children
      @ In, locs, list or None, fixed locations
      @ Out, loc1, loc2, int, the locations
    """
    calls.append(1)
    return original(offspring, locs)
  monkeypatch.setattr(mutators, 'locationsGenerator', counting)
  mutator = getattr(mutators, mutatorName)
  mutated = mutator(offsprings.copy(deep=True), dist, locs=None, mutationProb=0.0, variables=list(dist.keys()))
  assert not calls, 'locations were sampled for children that do not mutate'
  np.testing.assert_allclose(mutated.values, offsprings.values)


@pytest.mark.parametrize('mutatorName', ['swapMutator', 'scrambleMutator', 'inversionMutator'])
def test_mutator_applies_fixed_locs_to_every_child(mutatorName, monkeypatch):
  monkeypatch.setattr(randomUtils, 'randomPermutation', lambda values, engine=None: list(reversed(values)))
  offsprings, dist = _identicalChildren(nChildren=5)
  mutator = getattr(mutators, mutatorName)
  mutated = mutator(offsprings.copy(deep=True), dist, locs=[2, 6], mutationProb=1.0, variables=list(dist.keys()))
  changed = {tuple(np.flatnonzero(row != offsprings.values[0])) for row in mutated.values}
  assert len(changed) == 1, 'fixed <locs> must be used for every child'
  assert set(next(iter(changed))) <= set(range(2, 7))

if __name__ == "__main__":
  from pytest_runner import run_module
  run_module(__file__)

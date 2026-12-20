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
  Exponential decay y(t) = a exp(-k t) on t = 0, 1, ..., 10, for the time-dependent workflow tests.
  With a ~ U(1, 2) and k ~ U(0.1, 0.5): E[y](0) = 1.5 and, for t > 0,
  E[y](t) = 1.5 (exp(-0.1 t) - exp(-0.5 t)) / (0.4 t).
"""
import numpy as np

def run(raven, inputs):
  """
    @ In, raven, object, RAVEN container: reads a and k, sets time and y
    @ In, inputs, dict, unused
    @ Out, None
  """
  raven.time = np.arange(11, dtype=float)
  raven.y = raven.a * np.exp(-raven.k * raven.time)

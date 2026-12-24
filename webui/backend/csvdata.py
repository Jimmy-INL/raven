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
  A large printed CSV, thinned for the quick-plot panel: the header and every k-th row, so the
  browser never has to download and parse a file of hundreds of megabytes to draw it. Read-only.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import csv
import math

MAX_ROWS_DEFAULT = 20000
MAX_ROWS_LIMIT = 200000


def sampleCsv(path, maxRows=MAX_ROWS_DEFAULT):
  """
    The columns and an evenly strided subset of the rows of a CSV (blank lines skipped).
    @ In, path, Path, the CSV file
    @ In, maxRows, int, optional, most data rows to return (clamped to 1..MAX_ROWS_LIMIT)
    @ Out, sample, dict, {'columns': [str], 'rows': [[str]], 'total': int, 'step': int}
  """
  maxRows = max(1, min(int(maxRows), MAX_ROWS_LIMIT))
  with open(path, newline='', encoding='utf-8', errors='replace') as f:
    reader = csv.reader(f)
    header = next((r for r in reader if r), [])
    total = sum(1 for r in reader if r)
  step = max(1, math.ceil(total / maxRows))
  rows = []
  with open(path, newline='', encoding='utf-8', errors='replace') as f:
    reader = csv.reader(f)
    next((r for r in reader if r), None)
    i = 0
    for r in reader:
      if not r:
        continue
      if i % step == 0:
        rows.append(r)
      i += 1
  return {'columns': [h.strip() for h in header], 'rows': rows, 'total': total, 'step': step}

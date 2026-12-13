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
  ExternalXML handling in the GUI validator: resolved when the deck's directory is known, skipped
  (and counted) when only the text is available, as in the browser.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.pop('DISPLAY', None)

from webui.backend.validate import validateDeck

DECK = ROOT / 'tests' / 'framework' / 'Samplers' / 'NoVars' / 'mc.xml'


def testExternalXMLResolvedWithDirectory():
  result = validateDeck(DECK.read_text(), str(DECK.parent))
  assert result['ok'], result['errors']
  # the includes add IOStep and Print (checked by spec) and Dummy, PointSets, External (legacy-read)
  assert result['entities'] == 4 and result['legacy'] == 4
  assert result['externalSkipped'] == 0


def testExternalXMLSkippedWithoutDirectory():
  result = validateDeck(DECK.read_text())
  assert result['ok'], result['errors']
  assert result['externalSkipped'] == 5
  assert result['entities'] == 2   # MultiRun and MonteCarlo only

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
  Turn the LaTeX-flavored descriptions of RAVEN's input specs (written for the user manual) into
  light Markdown the GUI can show inline: \\xmlNode{x} -> `<x>`, \\textit{x} -> *x*, itemize -> bullets.
  Math ($...$) is kept as-is; the GUI shows it as code.

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import re

_BRACED = r'\{((?:[^{}]|\{[^{}]*\})*)\}'
_RULES = [
  (r'\\xmlNode' + _BRACED, r'`<\1>`'),
  (r'\\xmlAttr' + _BRACED, r'`\1`'),
  (r'\\xmlString' + _BRACED, r'`\1`'),
  (r'\\texttt' + _BRACED, r'`\1`'),
  (r'\\textit' + _BRACED, r'*\1*'),
  (r'\\emph' + _BRACED, r'*\1*'),
  (r'\\textbf' + _BRACED, r'**\1**'),
  (r'\\ref' + _BRACED, ''),
  (r'\\cite' + _BRACED, ''),
  (r'\\href\{([^{}]*)\}' + _BRACED, r'[\2](\1)'),
  (r'\\url' + _BRACED, r'\1'),
  (r'\\nb\b', 'Note:'),
  (r'\\default\b', 'Default:'),
  (r'\\begin\{(equation|align|eqnarray)\*?\}(.*?)\\end\{\1\*?\}', r'$$\2$$'),
  (r'\\(begin|end)\{(aligned|array|cases|split|gathered|matrix|pmatrix|bmatrix)\}(\{[^{}]*\})?', ''),
  (r'\\begin\{(itemize|enumerate|description)\}', '\n'),
  (r'\\end\{(itemize|enumerate|description)\}', '\n'),
  (r'\\item(\[[^\]]*\])?\s*', r'\n- \1 '),
  (r'\\\\', '\n'),
  (r'~', ' '),
  (r"``(.*?)''", r'"\1"'),
]
_COMPILED = [(re.compile(p), r) for p, r in _RULES]


def toMarkdown(text):
  """
    Convert a spec description to light Markdown.
    @ In, text, str, LaTeX-flavored description
    @ Out, text, str, Markdown
  """
  if not text:
    return ''
  out = text
  for _ in range(2):   # nested macros (e.g. \textit{\xmlNode{x}})
    for pattern, repl in _COMPILED:
      out = pattern.sub(repl, out)
  out = out.replace('- [', '- **[').replace('] ', ']** ', 1) if '- [' in out else out
  out = re.sub(r'\[([^\]]*)\]\*\*', r'\1**', out)
  lines = [' '.join(line.split()) for line in out.split('\n')]
  return '\n'.join(line for line in lines if line).strip()


def summary(markdown, limit=160):
  """
    First sentence of a description, for tooltips and palette cards.
    @ In, markdown, str, description
    @ In, limit, int, optional, max characters
    @ Out, text, str, one-line summary
  """
  first = markdown.split('\n', 1)[0]
  match = re.match(r'(.+?[.!?])(\s|$)', first)
  text = match.group(1) if match else first
  return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'

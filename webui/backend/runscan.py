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
Scan a RAVEN run folder for figures and describe them for the output dashboard. Works on any
folder: a Studio run's working directory, or an old run picked by hand.

  - Figures: every .png / .gif / .mp4 / .html / .svg in the folder (not recursive; RAVEN writes
    OutStreams into the WorkingDir itself). Per-frame stills a plotter also writes (name0.png ...)
    are kept with their plot rather than listed on their own.
  - Plot types: from the decks found next to the figures (the folder, then its parent: a deck
    usually sits one level above its WorkingDir). A file belongs to the <Plot> whose name it
    carries; RAVEN names it "<counter>-<plot name>[suffix].<ext>".
  - Without a deck (or for files no <Plot> claims) the kind is guessed from the file name.
  - Categories are only those that occur. Installed plugins may add their own (pluginhooks.py);
    without the plugin its figures are shown as generic figures.
  - Previews: a 480 px WebP still per figure and per-frame WebPs for animations, cached in
    <folder>/.dashboard/ (rebuilt when a figure changes).

  @author: Mohammad Abdo (@Jimmy-INL)
"""
import ast
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageSequence

from . import pluginhooks

FIGURE_EXT = {'.png': 'image', '.jpg': 'image', '.jpeg': 'image', '.svg': 'image', '.gif': 'animation', '.html': 'interactive', '.htm': 'interactive'}
SKIP = re.compile(r'^(dashboard_compact|\.)', re.I)
THUMB = 480
CACHE = '.dashboard'
VERSION = 5

PLOT_DIRS = [
  Path(__file__).resolve().parent,   # placeholder, replaced below when RAVEN is importable
]
TITLES = {
  'NSGAParetoFrontPlot': 'Pareto front (rank 1)', 'NSGAFrontAnimation': 'Pareto front evolution',
  'NSGAFrontRankAnimation': 'Fronts by rank over generations', 'NSGARankHistoryPlot': 'Rank share history',
  'NSGACrowdingDistancePlot': 'Crowding distance spread', 'HypervolumeMoviePlot': 'Hypervolume progression',
  'TradeoffSlicePlot': 'Trade-off density slices', 'ParetoDiagnosticsPlot': 'Pareto diagnostics',
  'ParetoSurfacePlot': 'Pareto surface (3 objectives)', 'AttainmentSurfacePlot': 'Attainment surface',
  'DominanceHeatMapPlot': 'Dominance heat map', 'AdjustedEpsilonOptimalPlot': 'Epsilon-efficient set',
  'PreferenceSweepAnimationPlot': 'Preference weight sweep', 'BubbleTradeoffPlot': 'Bubble trade-off (3 metrics)',
  'ThreeDConePlot': '3D dominance cones', 'ThreeDTubePlot': '3D convergence tube', 'ThreeDVectorPlot': '3D centroid drift',
  'FitnessFunnelPlot': 'Fitness funnel', 'DiversityRadarPlot': 'Diversity radar', 'OptParallelCoordinatePlot': 'Parallel coordinates',
  'SamplingCoverageMapPlot': 'Sampling coverage map', 'DecisionObjectiveMappingPlot': 'Decision to objective map',
  'ObjectiveContourAnimationPlot': 'Population on objective contours', 'ResponseSurfaceOverlayPlot': 'Response surface overlay',
  'RadvizEmbeddingPlot': 'Radviz embedding', 'StarCoordinatesPlot': 'Star coordinates', 'GlyphRadarPlot': 'Glyph radar of top designs',
  'ChordDiagramPlot': 'Variable association chords', 'ProsectionMatrixPlot': 'Prosection matrix',
  'SelfOrganizingMapPlot': 'Self-organizing map', 'ParetoChartPlot': 'Pareto chart by rank', 'PopulationPlot': 'Population in input and output space',
  'OptPath': 'Optimization path', 'SamplePlot': 'Samples', 'GeneralPlot': 'Plot', 'SyntheticCloud': 'Synthetic history cloud',
  'MultiRunUncertaintyPlot': 'Multi-run uncertainty band', 'FeasibilityRadarPlot': 'Feasibility radar',
  'FeasibleRegionObjectiveContourPlot': 'Feasible region contours', 'ConstraintViolationHeatmapPlot': 'Constraint violation heat map',
  'ConstraintActivityTimelinePlot': 'Constraint activity timeline',
}
# RAVEN's own categories, in dashboard order (key, name, hue); plugin categories come first
CATEGORIES = [
  ('anim', 'Animated / time series', 'indigo'), ('opt2d', 'Optimization 2D', 'magenta'), ('opt3d', 'Optimization 3D', 'teal'),
  ('radial', 'Radial / embeddings', 'magenta'), ('samples', 'Samples and data', 'amber'), ('other', 'Other figures', 'slate'),
]
HOOKS = []
_RADIAL = ('Radar', 'Radviz', 'StarCoordinates', 'Chord', 'SelfOrganizingMap')
_OPT3D = ('ThreeD', 'ParetoSurface', 'Bubble', 'FeasibleRegion')
_OPT2D = ('NSGA', 'Pareto', 'Attainment', 'Dominance', 'AdjustedEpsilon', 'Fitness', 'OptPath', 'Population', 'ParallelCoordinate',
          'Decision', 'ResponseSurface', 'Prosection', 'Constraint', 'Hypervolume', 'Tradeoff', 'Preference', 'SamplingCoverage')
_docCache = None


def configure(ravenRoot=None, pluginDirs=()):
  """
    Where plot classes live (for their one-line descriptions).
    @ In, ravenRoot, Path, optional, RAVEN checkout
    @ In, pluginDirs, list, optional, plugin folders (their src/Plotters, and their studio.py hooks)
    @ Out, None
  """
  global PLOT_DIRS, HOOKS, _docCache
  dirs = []
  if ravenRoot:
    dirs.append(Path(ravenRoot) / 'ravenframework' / 'OutStreams' / 'PlotInterfaces')
  for p in pluginDirs:
    dirs.append(Path(p) / 'src' / 'Plotters')
  PLOT_DIRS = [d for d in dirs if d.is_dir()]
  HOOKS = pluginhooks.load(pluginDirs)
  _docCache = None


def categories():
  """
    Every category, in dashboard order: the plugins' (from their studio.py), then RAVEN's.
    @ In, None
    @ Out, categories, list, [(key, name, hue)]
  """
  out, seen = [], set()
  for hook in HOOKS:
    for c in hook.call('dashboardCategories', default=[]) or []:
      if isinstance(c, dict) and c.get('key') and c['key'] not in seen:
        seen.add(c['key'])
        out.append((c['key'], c.get('name', c['key']), c.get('hue') if c.get('hue') in pluginhooks.HUES else 'slate'))
  return out + [c for c in CATEGORIES if c[0] not in seen]


def _fromPlugins(function, *args):
  """
    The first installed plugin's answer to a classify hook.
    @ In, function, str, hook name
    @ In, args, tuple, its arguments
    @ Out, answer, object or None, None when no plugin claims the figure
  """
  for hook in HOOKS:
    answer = hook.call(function, *args)
    if answer:
      return answer
  return None


def _docs():
  """
    @ In, None
    @ Out, docs, dict, plot class name -> first sentence of its docstring
  """
  global _docCache
  if _docCache is not None:
    return _docCache
  out = {}
  for folder in PLOT_DIRS:
    for path in folder.glob('*.py'):
      try:
        tree = ast.parse(path.read_text())
      except (SyntaxError, OSError, UnicodeDecodeError):
        continue
      for node in tree.body:
        if isinstance(node, ast.ClassDef):
          doc = ' '.join((ast.get_docstring(node) or '').split())
          if doc:
            out[node.name] = re.split(r'(?<=[.!?])\s', doc, 1)[0]
  out.setdefault('ObjectiveContourAnimationPlot', out.get('ObjectiveContourAnimation', ''))
  out.setdefault('OptParallelCoordinatePlot', out.get('OptParallelCoordinate', ''))
  _docCache = out
  return out


def _decks(folder):
  """
    <Plot> entities of the decks that could have written this folder: the folder itself, then
    its parent (decks usually sit one level above their WorkingDir), then a kept Studio copy.
    @ In, folder, Path, the figure folder
    @ Out, plots, dict, plot name -> {'subType', 'settings', 'deck'}
  """
  plots = {}
  candidates = list(folder.glob('*.xml')) + list(folder.parent.glob('*.xml')) + [folder / 'deck.xml']
  for deck in candidates:
    if not deck.is_file() or deck.stat().st_size > 5_000_000:
      continue
    try:
      root = ET.parse(deck).getroot()
    except (ET.ParseError, OSError):
      continue
    if root.tag != 'Simulation':
      continue
    for plot in root.iter('Plot'):
      name = plot.attrib.get('name')
      if name and name not in plots:
        plots[name] = {'subType': plot.attrib.get('subType', 'GeneralPlot'), 'deck': deck.name,
                       'settings': {c.tag: (c.text or '').strip() for c in plot if isinstance(c.tag, str) and (c.text or '').strip()}}
  return plots


def _classify(name, info, exts):
  """
    Category and labels of one figure.
    @ In, name, str, plot name
    @ In, info, dict or None, the plot's deck entry (None when no deck claims the file)
    @ In, exts, set, file extensions the plot produced
    @ Out, meta, dict, category, label, view, cycle, quantity, doc, subType
  """
  animated = '.gif' in exts or '.mp4' in exts
  if info is None:
    # no deck: read the file name the way the old dashboard did
    key = name.lower()
    if animated:
      cat = 'anim'
    elif any(k in key for k in ('radviz', 'chord', 'glyph', 'star_coordinates', 'self_organizing', 'radar')):
      cat = 'radial'
    elif any(k in key for k in ('three_d', 'surface', 'bubble', 'cone', 'tube')):
      cat = 'opt3d'
    elif any(k in key for k in ('pareto', 'nsga', 'front', 'opt', 'population', 'fitness', 'hypervolume', 'dominance')):
      cat = 'opt2d'
    else:
      cat = 'other'
    cat = _fromPlugins('classifyFile', name, animated) or cat  # a plugin knows its own file names
    return {'cat': cat, 'label': name.replace('_', ' ').strip().capitalize(), 'subType': '', 'doc': '', 'family': '',
            'view': 'Animation' if animated else '', 'cycle': '', 'quantity': '', 'note': ''}
  kind = info['subType'].split('.')[-1]
  s = info['settings']
  family = info['subType'].split('.')[0] if '.' in info['subType'] else 'RAVEN'
  meta = {'subType': info['subType'], 'doc': _docs().get(kind, ''), 'family': family, 'cycle': '', 'quantity': '', 'view': '', 'note': ''}
  claimed = _fromPlugins('classifyPlot', name, kind, dict(s), animated)
  if isinstance(claimed, dict) and claimed.get('cat'):
    meta.update({k: claimed.get(k) or meta.get(k, '') for k in ('cat', 'label', 'quantity', 'cycle', 'view', 'note')})
    meta['label'] = meta['label'] or name.replace('_', ' ').capitalize()
    return meta
  if animated:
    meta['cat'] = 'anim'
  elif any(k in kind for k in _RADIAL):
    meta['cat'] = 'radial'
  elif any(k in kind for k in _OPT3D):
    meta['cat'] = 'opt3d'
  elif any(k in kind for k in _OPT2D):
    meta['cat'] = 'opt2d'
  elif kind in ('SamplePlot', 'GeneralPlot', 'SyntheticCloud', 'MultiRunUncertaintyPlot'):
    meta['cat'] = 'samples'
  else:
    meta['cat'] = 'other'
  meta['view'] = 'Animation' if animated else '3D' if meta['cat'] == 'opt3d' else ''
  meta['label'] = TITLES.get(kind, name.replace('_', ' ').capitalize()) if kind != 'GeneralPlot' else name.replace('_', ' ').capitalize()
  return meta


def _stamp(paths):
  """
    @ In, paths, list, files
    @ Out, stamp, str, changes when any file changes
  """
  # installing or removing a plugin changes which slots exist, so it invalidates the cache too
  h = hashlib.sha1(f"{VERSION}:{','.join(h.name for h in HOOKS)}".encode())
  for p in sorted(paths):
    st = p.stat()
    h.update(f'{p.name}:{st.st_size}:{int(st.st_mtime)}'.encode())
  return h.hexdigest()[:16]


def _previews(folder, fid, primary, cache):
  """
    480 px WebP still and (for animations) per-frame WebPs with their durations, cached.
    @ In, folder, Path, figure folder
    @ In, fid, str, figure id
    @ In, primary, Path, the picture to preview (PNG/JPG/GIF)
    @ In, cache, Path, cache folder
    @ Out, out, dict, {'thumb', 'frames'?, 'durations'?, 'size': [w, h]}
  """
  thumb = cache / f'{fid}.webp'
  out = {'thumb': thumb.relative_to(folder).as_posix()}
  try:
    im = Image.open(primary)
  except (OSError, ValueError):
    return out
  n = getattr(im, 'n_frames', 1)
  out['size'] = list(im.size)
  if not thumb.exists() or thumb.stat().st_mtime < primary.stat().st_mtime:
    first = next(ImageSequence.Iterator(im)).convert('RGB') if n > 1 else im.convert('RGB')
    first.thumbnail((THUMB, THUMB))
    first.save(thumb, 'WEBP', quality=82, method=4)
  if n > 1:
    fdir = cache / 'frames' / fid
    fdir.mkdir(parents=True, exist_ok=True)
    frames, durations = [], []
    for i, frame in enumerate(ImageSequence.Iterator(im)):
      path = fdir / f'{i:03d}.webp'
      if not path.exists() or path.stat().st_mtime < primary.stat().st_mtime:
        f = frame.convert('RGB')
        f.thumbnail((1400, 1400))
        f.save(path, 'WEBP', quality=86, method=4)
      frames.append(path.relative_to(folder).as_posix())
      durations.append(max(20, int(frame.info.get('duration', 100) or 100)))
    out['frames'], out['durations'] = frames, durations
  return out


def _series(folder, fid, series, cache, maxFrames=240):
  """
    A numbered series of PNGs as an animation: a thumbnail of the last frame and per-frame WebPs
    (evenly thinned to maxFrames for very long series).
    @ In, folder, Path, figure folder
    @ In, fid, str, figure id
    @ In, series, list, the PNGs in order
    @ In, cache, Path, cache folder
    @ In, maxFrames, int, optional, most frames to keep
    @ Out, out, dict, {'thumb', 'frames', 'durations', 'size'}
  """
  step = max(1, -(-len(series) // maxFrames))
  picked = series[::step]
  if picked[-1] is not series[-1]:
    picked.append(series[-1])
  fdir = cache / 'frames' / fid
  fdir.mkdir(parents=True, exist_ok=True)
  frames = []
  for i, src in enumerate(picked):
    path = fdir / f'{i:04d}.webp'
    if not path.exists() or path.stat().st_mtime < src.stat().st_mtime:
      im = Image.open(src).convert('RGB')
      im.thumbnail((1400, 1400))
      im.save(path, 'WEBP', quality=84, method=4)
    frames.append(path.relative_to(folder).as_posix())
  last = Image.open(series[-1])
  thumb = cache / f'{fid}.webp'
  if not thumb.exists() or thumb.stat().st_mtime < series[-1].stat().st_mtime:
    t = last.convert('RGB'); t.thumbnail((THUMB, THUMB)); t.save(thumb, 'WEBP', quality=82, method=4)
  return {'thumb': thumb.relative_to(folder).as_posix(), 'frames': frames, 'durations': [120] * len(frames),
          'size': list(last.size), 'seriesLength': len(series)}


def scan(folder):
  """
    Every figure in a folder, matched to its plot, categorized, with previews.
    @ In, folder, str or Path, the folder
    @ Out, result, dict, {'folder', 'decks', 'categories': [{'key', 'name', 'count'}], 'figures': [...]}
  """
  folder = Path(folder).expanduser().resolve()
  files = [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in FIGURE_EXT and not SKIP.match(p.name)] if folder.is_dir() else []
  cache = folder / CACHE
  stamp = _stamp(files)
  index = cache / 'index.json'
  if index.is_file():
    try:
      cached = json.loads(index.read_text())
      if cached.get('stamp') == stamp:
        return cached['result']
    except (OSError, ValueError):
      pass
  plots = _decks(folder)
  names = sorted(plots, key=len, reverse=True)
  owned, loose = {}, {}
  for f in files:
    stem = re.sub(r'^\d+-', '', f.stem)
    owner = next((n for n in names if stem == n or stem.startswith(n + '_') or re.fullmatch(re.escape(n) + r'\d+', stem)), None)
    if owner:
      owned.setdefault(owner, []).append(f)
    else:
      # no deck entry: group a plotter's extra files with their base name ("x_interactive.html" with "x.png")
      base = re.sub(r'(_interactive|_bars_animation|_animation|\d+)$', '', stem)
      loose.setdefault(base, []).append(f)
  cache.mkdir(exist_ok=True)
  figures = []
  for name, group in list(owned.items()) + list(loose.items()):
    info = plots.get(name)
    exts = {f.suffix.lower() for f in group}
    meta = _classify(name, info, exts)
    order = ['.gif', '.png', '.jpg', '.jpeg', '.svg', '.html', '.htm']
    group = sorted(group, key=lambda f: (order.index(f.suffix.lower()) if f.suffix.lower() in order else 99, len(f.name)))
    pictures = [f for f in group if f.suffix.lower() in ('.gif', '.png', '.jpg', '.jpeg')]
    html = next((f for f in group if f.suffix.lower() in ('.html', '.htm')), None)
    fid = re.sub(r'[^A-Za-z0-9_.-]', '_', name)
    figure = {'id': fid, 'plot': name, **meta, 'deck': info['deck'] if info else '', 'settings': info['settings'] if info else {},
              'files': [f.name for f in group], 'html': html.name if html else None,
              'bytes': sum(f.stat().st_size for f in group)}
    # a plot RAVEN draws once per realization (SamplePlot, OptPath...) leaves a numbered series
    # "1-x.png" ... "N-x.png": that is one figure whose frames are the series, newest last
    counter = lambda f: int(m.group(1)) if (m := re.match(r'^(\d+)-', f.name)) else -1
    series = sorted((f for f in pictures if f.suffix.lower() == '.png' and counter(f) >= 0), key=counter)
    if len(series) > 2 and not any(f.suffix.lower() == '.gif' for f in pictures):
      figure.update(_series(folder, fid, series, cache))
      figure['primary'] = figure['still'] = series[-1].name
      figure['kind'] = 'animation'
      figure['view'] = figure.get('view') or 'Series'
      figure['files'] = [f.name for f in series] + [f.name for f in group if f not in series]
    elif pictures:
      main = pictures[0]
      still = next((f for f in pictures if f.suffix.lower() != '.gif' and not re.search(r'\d\.png$', f.name)), None) or main
      figure['primary'] = main.name
      figure['still'] = still.name
      figure['kind'] = 'animation' if main.suffix.lower() == '.gif' else 'image'
      figure.update(_previews(folder, fid, main, cache))
    elif html:
      figure['primary'] = html.name
      figure['still'] = None
      figure['kind'] = 'interactive'
      figure['thumb'] = None
    figures.append(figure)
  order = categories()
  keys = [c[0] for c in order]
  for f in figures:
    if f['cat'] not in keys:  # a plugin named a slot it did not declare
      f['cat'] = 'other'
  present = {f['cat'] for f in figures}
  cats = [{'key': k, 'name': n, 'hue': h, 'count': sum(1 for f in figures if f['cat'] == k)} for k, n, h in order if k in present]
  result = {'folder': str(folder), 'decks': sorted({p['deck'] for p in plots.values()}), 'categories': cats,
            'figures': sorted(figures, key=lambda f: (keys.index(f['cat']), f['label'], f['plot']))}
  index.write_text(json.dumps({'stamp': stamp, 'result': result}))
  return result


if __name__ == '__main__':
  import sys
  r = scan(sys.argv[1])
  print(len(r['figures']), 'figures in', r['folder'], 'decks', r['decks'])
  for c in r['categories']:
    print(f"  {c['count']:3d}  {c['name']}")

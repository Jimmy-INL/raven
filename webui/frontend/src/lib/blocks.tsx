// Visual identity of each RAVEN block: hue token, icon, and the plain-language role shown to users.
import {
  Database, Dices, FileText, Gauge, LineChart, Box, Sigma, SquareFunction, Table2, Target, Workflow, Settings2, ClipboardCheck, ListTree,
  type LucideIcon,
} from 'lucide-react'

export interface BlockLook {
  icon: LucideIcon
  hue: string          // CSS var
  noun: string         // singular, sentence case
  role: string         // what it does, for the palette and coach
}

export const BLOCKS: Record<string, BlockLook> = {
  Steps: { icon: Workflow, hue: 'var(--b-Steps)', noun: 'Step', role: 'Runs part of the study: wires a model to its inputs, sampler and outputs.' },
  Samplers: { icon: Dices, hue: 'var(--b-Samplers)', noun: 'Sampler', role: 'Chooses the input points the model is run at.' },
  Optimizers: { icon: Target, hue: 'var(--b-Optimizers)', noun: 'Optimizer', role: 'Searches the inputs for the best objective value.' },
  Models: { icon: Box, hue: 'var(--b-Models)', noun: 'Model', role: 'What RAVEN evaluates: a code, a Python model, a surrogate or a post-processor.' },
  Distributions: { icon: Sigma, hue: 'var(--b-Distributions)', noun: 'Distribution', role: 'The uncertainty of an input variable.' },
  DataObjects: { icon: Table2, hue: 'var(--b-DataObjects)', noun: 'Data object', role: 'Holds inputs and outputs of runs in memory.' },
  OutStreams: { icon: LineChart, hue: 'var(--b-OutStreams)', noun: 'Output', role: 'Writes data to files or draws plots.' },
  Functions: { icon: SquareFunction, hue: 'var(--b-Functions)', noun: 'Function', role: 'User Python code: constraints, goals, derived values.' },
  Metrics: { icon: Gauge, hue: 'var(--b-Metrics)', noun: 'Metric', role: 'Measures distance or similarity between data.' },
  Files: { icon: FileText, hue: 'var(--b-Files)', noun: 'File', role: 'Files a model reads or writes.' },
  Databases: { icon: Database, hue: 'var(--b-Databases)', noun: 'Database', role: 'Data stored on disk (HDF5, NetCDF).' },
  RunInfo: { icon: Settings2, hue: 'var(--b-RunInfo)', noun: 'Run settings', role: 'Working folder, step order, parallel batch size.' },
  TestInfo: { icon: ClipboardCheck, hue: 'var(--b-RunInfo)', noun: 'Test record', role: 'Regression-test metadata: name, author, what it checks.' },
  VariableGroups: { icon: ListTree, hue: 'var(--b-RunInfo)', noun: 'Variable group', role: 'A named list of variables, used wherever a variable list is.' },
  'Deck settings': { icon: Settings2, hue: 'var(--b-RunInfo)', noun: 'Deck settings', role: 'Sections that configure the whole deck.' },
}

export const look = (block: string): BlockLook => BLOCKS[block] ?? BLOCKS.Functions

// Most-used entity types first in the palette (from how often they appear in RAVEN's own tests).
export const POPULAR: Record<string, string[]> = {
  Steps: ['MultiRun', 'IOStep', 'RomTrainer', 'PostProcess', 'SingleRun'],
  Samplers: ['MonteCarlo', 'Grid', 'Stratified', 'SparseGridCollocation', 'LimitSurfaceSearch', 'CustomSampler'],
  Optimizers: ['GradientDescent', 'GeneticAlgorithm', 'MultiObjectiveGeneticAlgorithm', 'SimulatedAnnealing', 'BayesianOptimizer'],
  Models: ['ExternalModel', 'ROM', 'Code', 'PostProcessor', 'EnsembleModel'],
  Distributions: ['Normal', 'Uniform', 'Triangular', 'LogNormal', 'Beta', 'Exponential'],
  DataObjects: ['PointSet', 'HistorySet', 'DataSet'],
  OutStreams: ['Print', 'Plot'],
}

// Block order in the palette: the order a study is usually assembled in.
// sections that configure the whole deck (one RunInfo, one TestInfo, any number of variable groups)
export const SETTINGS_BLOCKS = ['RunInfo', 'VariableGroups', 'TestInfo']
export const PALETTE_ORDER = ['Models', 'Distributions', 'Samplers', 'Optimizers', 'DataObjects', 'Steps', 'OutStreams', 'Functions', 'Metrics', 'Files', 'Databases']

// Plain-language fallbacks where RAVEN's spec shares one description across types.
export const TYPE_HINTS: Record<string, string> = {
  'Steps/MultiRun': 'Runs the model many times at points a sampler or optimizer chooses.',
  'Steps/SingleRun': 'Runs the model once with the inputs as given.',
  'Steps/IOStep': 'Moves data: loads files into data objects, or writes data to files and plots.',
  'Steps/RomTrainer': 'Trains a reduced-order model (surrogate) on data.',
  'Steps/PostProcess': 'Runs a post-processor on data, e.g. statistics or clustering.',
}

# RAVEN Studio: plan and open decisions

Living plan for RAVEN Studio. Revisit it before starting the next piece of work. Visual design
rules are in [DESIGN.md](DESIGN.md); how to run it is in [README.md](README.md). Last updated
2026-12-24.

## Where things stand

| Piece | State | Where |
|---|---|---|
| Canvas, Outline, XML, Run, Results views | Built and tested | `webui/frontend/src` |
| Run console + Python env check | Built. Env chip next to Run; library-version failure explained, opt-in "Run anyway" | `modes/RunMode.tsx`, `shell/EnvStatus.tsx`, `backend/envcheck.py` |
| Results view | Top-level view (key `5`): one run bar (this deck's last run, recent runs, Browse); tabs Plots (the dashboard, embedded without its own run bar) and Data files (the former Run > Outputs) | `modes/ResultsMode.tsx`, `modes/DashboardFrame.tsx`, `modes/Outputs.tsx`, `public/dashboard/`, `backend/runscan.py` |
| Palette blocks from real decks | Filled-in blocks cut from RAVEN's own decks (user guide first; decks meant to fail, gold and ErrorChecks skipped); Insert, or Insert with what it uses | `shell/PaletteSnippets.tsx`, `backend/snippets.py`, `backend/companions.py` |
| Decks opened from a file | Run from their own folder (found by content, or asked) | `shell/DeckFolder.tsx`, `/api/decks/locate` |
| Branch | `studio_workflows` on origin (Jimmy-INL fork); no PR yet | |
| Language server (VS Code) | Separate PR #2657, not connected to Studio (on hold by choice) | `~/projects/raven-lsp` |
| Plugin hooks | Dashboard slots and labels, and input explorers (Explore view), from a plugin's `studio.py` (section 5) | `backend/pluginhooks.py`, `modes/ExploreMode.tsx` |

## 1. Dashboard and Studio: one app, two places to look at results

The dashboard was a separate page with its own server, unable to see Studio's runs except through
the folder browser. Since 2026-12-24 it is inside Studio, served by Studio's backend, as the
Results view's Plots tab.

### Decided and built (2026-12-24): a top-level "Results" view

**Status: built** (`modes/ResultsMode.tsx`, on `studio_workflows`). Run bar (which folder,
how it got there, the deck that wrote it, when; a warning when that is not the open deck), picker
(This deck's last run / Recent runs with a filter / Browse...), tabs **Plots** (the dashboard iframe,
URL contract unchanged) and **Data files** (Outputs + CsvPlot over any folder, through the read-only
`/api/results/files` and `/api/results/csv` routes). A clean run switches to Results with a "Back to the
log" toast; Run keeps only its log plus "Open in Results". `?run=` deep link, key `5` (Explore moved
to `6`), last folder remembered per deck. There is one run bar: embedded (`embedded=1`) the dashboard
hides its own and reports what it shows with its `dashboard:run` message. A working directory RAVEN
has not written yet is an answer (`exists: false`), not a 404.

The design as proposed:

Studio's top bar becomes **Canvas | Outline | XML | Run | Results**, all over the same deck:

- **Run → Results, automatically.** When a run finishes cleanly, Studio switches to Results,
  opened on that run's working directory. On failure it stays on the log.
- **Results → back to building in one click** (or key `1`). The deck is not touched by
  looking at results.
- **Results can open any old run** (recent-runs list and folder browser), without opening its
  deck. The run bar says which run you are looking at, so building deck A while viewing deck B's
  old results is never confusing.
- **Deep link:** `?run=<folder>` opens Results on that folder, so a run can be bookmarked or sent.
- Keyboard: `5` for Results, alongside `1`-`4` for the other views.

### Reconcile with the uncommitted Outputs tab

Another session added a Log / Outputs toggle inside the Run view (a tick-a-checkbox tile list).
It overlaps the dashboard. Proposal: keep **one** results surface, the dashboard below, and reuse
the good parts of that work:

- keep: its `workingDirOf` (where RAVEN writes a deck's outputs), the "only files changed since
  the run started" filter, the per-deck memory, and showing CSV / text / PDF outputs, which the
  dashboard does not do yet;
- drop: the tick-list picker (the dashboard's empty slots replace it);
- fix (done): `backend/app.py` had two `runFile` routes with overlapping paths; only
  `/api/runs/{runId}/file/{relPath:path}` remains.

**Resolved:** Results is its own top-level view; the Run view's Outputs toggle is gone and Outputs is its Data files tab; the duplicate `runFile` route is gone. Original question: which work the Studio worktree keeps (that session's, mine, or a merge as
above), and whether Results is its own top-level view (proposed) or a tab inside Run.

## 2. The output dashboard (the preview to fold in)

What the user asked for, and what the preview does (tested in a real browser):

- **Starts empty.** One empty slot per kind of plot **present in the run folder**; nothing is
  shown until chosen. A plugin's slots appear only when it is installed (section 5).
- **Run folder is the source.** After a Studio run: that run's working directory. Otherwise
  **Recent runs** (folders that a RAVEN deck writes to, found by reading the deck's
  `<WorkingDir>`) or **Browse…** to any folder (each folder shows its figure count).
- **Fill a slot:** its dropdown, drag a plot from the left list onto it, or select it and click a
  plot. **Drag onto empty space makes a new tile there.** "+ Add tile" for an any-plot tile.
- **Arrange:** drag a tile's header to move it (others reflow), corner to resize (1-4 wide,
  1-2 tall), **⇔ for two tiles wide**, x to remove, undo, reset. The layout is remembered per run.
- **Animations** play in the tile: rewind, step, play/pause, scrubber, Loop / Once / Reflect,
  speed. A numbered series (`1-x.png` ... `N-x.png`, e.g. SamplePlot) plays as one animation.
- **Interactive HTML:** shown scaled in the tile (plot and text in proportion) and **↗ opens it
  in its own browser tab**, as the old dashboard did.
- **Plot details** for the selected tile: RAVEN's description of the plot class, its settings
  from the deck, its files.
- **Plot recognition:** from the deck next to the figures (folder or parent): each file is
  matched to the `<Plot>` whose name it carries, so labels and views come from the plot's own
  settings (a plugin's plots: from its hook). Without a deck it falls back to file names.
- **Efficiency:** previews (480 px WebP) and animation frames are built once per folder and
  cached; reopening a folder takes about 1 ms.

Files: `backend/runscan.py` (folder scan), the `/api/results/...` routes in `backend/app.py`, and
`public/dashboard/dashboard.html` + `dashboard.js` (the page, embedded in Results as an iframe).

### To do when folding it in

1. Done: `runscan.py` is in `webui/backend/`; routes `/api/results/scan`, `/api/results/runs`,
   `/api/results/dirs`, `/api/results/file` (path-checked).
2. Not done: the page is embedded as an iframe in the Results view, not ported to React.
3. Done: Run → Results on success; `?run=` deep link.
4. Done: the non-plot outputs (CSV preview, text, PDF) are the Results view's Data files tab.
5. Decide where previews are cached: inside each run folder (`.dashboard/`, today) or a central
   cache under the user's home. **Decision needed.**
6. Recent-runs search covers installed plugins' folders (done).

### Known limits

- `interfaceCheck` cannot produce plots: it replaces the simulation code with `echo`, so the code
  writes nothing to plot.
- Interactive HTML from some plotters loads Plotly from a CDN, so it needs a network connection.

## 3. Frontend tools: our stack against the current state of the art

Checked 2026-12-14 against npm / PyPI and official release notes (web search was unavailable, so
pages were fetched directly). Items marked *unverified* were not confirmed.

### Our stack against current releases

| Tool (ours → latest) | What changed | Upgrade risk |
|---|---|---|
| Vite 6 → 8.4 | One Rust bundler (Rolldown) + Oxc; 10-30x faster builds ([blog](https://vite.dev/blog/announcing-vite8)) | Low. Node 20.19+; plugin-react v6 drops Babel |
| Zustand 4 → 5.1 | Cleanup ([release](https://github.com/pmndrs/zustand/releases/tag/v5.0.0)) | Low. No default export; persist middleware changed |
| Motion 12 → 15 | Smaller initial bundle, faster SVG ([changelog](https://github.com/motiondivision/motion/blob/main/CHANGELOG.md)) | Low (we use public API only) |
| React 18.3 → 19.3 | Actions, `useOptimistic`, stable View Transitions; React Compiler 1.0 stable ([blog](https://react.dev/blog/2026/09/09/react-19-3)) | Medium; the ecosystem now expects 19 |
| React Flow 12 → 13.1 | Split stores, faster ([changelog](https://github.com/xyflow/xyflow/blob/main/packages/react/CHANGELOG.md)) | **Real canvas rework**: `useStore` replaced, changeset class in `onNodesChange`, `fitView` padding now in pixels |
| Tailwind 3.4 → 4.3 | Config in CSS, faster engine ([blog](https://tailwindcss.com/blog/tailwindcss-v4)) | **Needs Safari 16.4+ / Chrome 111+ / Firefox 128+**; check lab browsers |
| TypeScript 5.6 → 7.0 | Native Go port, about 10x faster ([blog](https://devblogs.microsoft.com/typescript/announcing-typescript-7-0/)) | Wait: no programmatic API until 7.1; lint tooling breaks |

### Established alternatives

| Option | Verdict for RAVEN Studio |
|---|---|
| Svelte 5, Solid 2, Vue 3.5, Angular | Not worth a rewrite: React has the strongest node editor, CodeMirror bindings and schema-form libraries |
| RJSF, JSON Forms | Worth it **if** RAVEN's spec can be exported as JSON Schema cheaply; could replace custom form code (XML quirks may still need custom widgets) |
| Rete.js, LiteGraph | Keep React Flow: real DOM nodes hold forms; Comfy's LiteGraph fork is archived |
| react-grid-layout, dockview | Candidates for the dashboard grid (react-grid-layout) or an IDE-style dockable workbench (dockview). Avoid golden-layout (last release 2022) |
| Plotly 4, ECharts 6, Vega-Lite 6 | Keep Plotly (RAVEN already writes Plotly HTML). ECharts for very large series; Vega-Lite specs are the easiest for an LLM to write |
| Panel, NiceGUI, Streamlit, Dash, Reflex, Trame | Python-only frameworks cannot easily do the node canvas. **Trame** if VTK / 3D viewers are ever needed; Panel for a cheap embedded results tab |

### Early-stage: UI SDKs, declarative and generative UI

| Approach | Maturity | Fit |
|---|---|---|
| **json-render** (Vercel Labs; component catalog with schemas, model emits JSON, React renders) ([repo](https://github.com/vercel-labs/json-render)) | Pre-1.0 | **Most promising**: RAVEN's schema becomes the catalog, so an assistant can only produce valid deck or dashboard pieces. Renders offline |
| **A2UI** (agent-to-UI declarative standard) ([repo](https://github.com/a2ui-project/a2ui)) | Spec 1.0, renderers 0.17 | Same idea as a cross-vendor standard; fits "build me a sensitivity dashboard" |
| **CopilotKit** + **AG-UI** protocol ([docs](https://docs.ag-ui.com/introduction)) | Production / 1.0 | Fastest route to an in-app assistant; some features push its hosted cloud (*unverified*) |
| **MCP Apps** / MCP-UI ([repo](https://github.com/modelcontextprotocol/ext-apps)) | Stable spec | RAVEN tools and plots inside Claude, VS Code or ChatGPT; pairs with the language server, does not replace Studio |
| Vercel AI SDK UI ([docs](https://ai-sdk.dev/docs/ai-sdk-ui/generative-user-interfaces)) | Production (RSC variant experimental) | Usable via tool calls; skip RSC |
| OpenAI Apps SDK, Thesys, tldraw make-real | ChatGPT-only / hosted & closed / archived | Avoid |
| v0, bolt, Lovable | Code generators, not runtimes | Prototyping only |

Every generative option needs an LLM; on offline lab networks that means a locally hosted model
(vLLM, Ollama). Studio already generates its UI from RAVEN's schema at runtime, so json-render or
A2UI would standardize what it does rather than replace it.

### Recommendation

- **Now:** Vite 8, Zustand 5, Motion 15.
- **Next:** React 19.3 with the Compiler, and React Flow 13, as one planned canvas refactor.
- **After checking lab browsers:** Tailwind 4.
- **Watch:** TypeScript 7.1; json-render / A2UI for an assistant; MCP Apps for RAVEN in VS Code;
  RJSF if a JSON Schema export is cheap.
- **Avoid:** framework switches, golden-layout, LiteGraph, make-real, AI SDK RSC, closed
  generative-UI services.


## Fixed 2026-12-14: decks opened with "Open file…" ran from the wrong folder

Symptom: an old test deck (`testGATownsendConstrainedInvLin.xml`) failed with "The path provided for
the ExternalModel named townsend does not exist". Cause: a browser never tells the page which folder
a picked file came from, so Studio ran the deck from its run scratch folder, and the deck's
`ModuleToLoad="../../../../../AnalyticModels/..."` pointed nowhere. Fix: on open, Studio asks the
backend (`POST /api/decks/locate`) whether the deck has relative paths and finds an identical copy in
the RAVEN checkout and plugins; one match is used automatically, otherwise a "Where does this deck
live?" dialog asks (also shown on Run if no folder is set). Test: `testOpenedDeckIsLocatedByContent`.
Note: a run from the deck's real folder writes outputs there (its WorkingDir), as `raven_framework`
from the terminal does.


## Added 2026-12-14: Python environment check before running

A chip next to Run shows whether the environment RAVEN will run in matches this RAVEN's
`dependencies.xml` (green: ready; amber: N libraries out of date; red: missing, or no env).
Clicking it lists each library (has / needs), the fix command (`scripts/establish_conda_env.sh
--install`, copyable with the real RAVEN path) and a re-check button. It re-checks after every run.

It does **not** check "is raven_libraries activated": `raven_framework` activates
`$RAVEN_LIBS_NAME` (or `.ravenrc`, default `raven_libraries`) itself on every run, so the GUI's
shell does not matter. The mismatch the user hit was *inside* the right env (numpy 1.26 vs 2.2 and
10 more). The check runs RAVEN's own `establish_conda_env.sh` + `library_handler.checkLibraries()`
in a clean shell, so it cannot disagree with a real run (`backend/envcheck.py`, `GET /api/env`,
about 2 s first time, cached until `dependencies.xml` / `.ravenrc` / `RAVEN_LIBS_NAME` change;
started at server startup). Test: `testEnvironmentCheckUsesRavensOwnTools`.

## 5. Plugin hooks: plugins teach Studio about their own outputs and inputs

Studio's open code knows nothing about any plugin. A plugin may ship a `studio.py` (plugin root
or `src/`) that Studio loads **by path** when the plugin is installed (`backend/pluginhooks.py`);
the plugin package itself is never imported, and a plugin without one is unaffected. If the
plugin is not installed, nothing of it appears: its figures are shown as generic figures.

### Done: output dashboard hooks (`STUDIO_API = 1`)
- `dashboardCategories()` -> extra dashboard slots `{key, name, hue}`, shown before RAVEN's;
  `hue` is a colour token name (amber, teal, indigo, magenta, violet, slate).
- `classifyPlot(name, kind, settings, animated)` -> `{cat, label, quantity?, cycle?, view?, note?}`
  for a figure a deck's `<Plot>` wrote, or None if not the plugin's.
- `classifyFile(name, animated)` -> slot key for a figure no deck claims, or None.
- A hook that raises is skipped (logged once); a wrong `STUDIO_API` is ignored. The preview
  cache is keyed on the installed hooks, so adding or removing a plugin re-scans.
- Tests: `testPluginDashboardHooks`, `testPluginWithoutMatchingApiIsIgnored`.

### Done: input explorers (`exploreInput`, first version)
- Open file asks the installed plugins (`POST /api/explore`); a file a plugin recognizes opens in
  the **Explore** view (the tab appears only then) instead of being read as a deck.
- Left: the file in an editor. Right: the plugin's summary, checks and drawings ('grid' maps with
  layers, 'stack' axial zones to scale). Hover or click either side; the other lights up. A repeat
  token (`16*20.955`) lights every part it defines. Edits re-run the plugin (250 ms debounce).
- Colours: the validated 8-slot categorical set, light and dark (`.xp-root` in `index.css`).
- Tests: `testExploreRouteUsesPluginExplorers`; browser check driving the editor with `?e2e`.

### Done: plugin-drawn views and walkthroughs
- A view of kind `svg`: the plugin's own drawing, in layers. Parts carry `data-part` (the link id its spans
  use), `data-group` (lit together), `data-tip`, `data-show` (click switches layer). Studio sanitizes it (no
  scripts, event attributes, foreign objects or external links) and does the linking, pinning, theming and live
  re-parse, so a plugin keeps its own look instead of Studio's generic grid.
- `steps`: a walkthrough (Walk through / Prev / Next, caption, the parts it lights, the layer it shows, the
  lines of the card it explains).
- `text`: a plugin that expands the file (a deck with its includes inlined) returns the text its spans refer
  to, and Studio shows that.
- Tests: `SvgCard.test.ts` (sanitizer, groups).

### Next: more explorers (design)
Open a plugin's own input (geometry XML, YAML, a code deck) and see what it describes beside the
editor; hover the drawing to light up the defining line, hover a line to light up the part.

1. **Hook:** `inputExplorers()` -> list of `{id, title, match(path, text) -> bool,
   explore(text) -> {spans, scene, captions}}`.
   `spans` maps a part id to character ranges of the input, `[[line, firstChar, lastChar], ...]`,
   computed by the plugin from its parsed model (so links are exact, not regex guesses).
2. **One drawing format** so Studio needs one renderer: SVG primitives with ids (rect / hex
   cell, polygon, circle, band, label, layer, colour-by-value with legend) plus an image layer.
3. **Studio side:** CodeMirror editor + scene side by side; linking done only from `spans`
   (hover either side, click to pin, scroll into view); live re-run on edit (debounced), parse
   errors on the line, last good picture kept.
4. **Access:** explorer routes exist only for installed plugins; a file is parsed only by the
   plugin that claims it; plugin-specific designs and code live in the plugin's own repository.

Build order: hook + renderer + span linking with a small open example (RAVEN's own `<Samplers>`
grid or a Distribution plot) so it is testable without any plugin; then plugin explorers in the
plugins' repos; then live re-parse.

## 6. Workflow templates: start from a complete study (first version done 2026-12-16, branch `studio_workflows`)

The user picks a study from a gallery, answers a short form, and Studio puts the complete deck on the
canvas as ordinary, editable blocks. No language model: clicks and fields only (decided 2026-12-16).

Where the templates live (decided 2026-12-16, option B): in RAVEN, as RAVEN input templates, so Studio,
the language server and a command line can all use them and rook tests them.
- `ravenframework/InputTemplates/Workflows/`: one `Template` subclass (RAVEN's
  `InputTemplates/TemplateBaseClass.py`) and one skeleton deck per workflow, plus a registry
  (`catalog()`, `build(id, values)`). Each template declares its form: fields of kind `model`,
  `variables` (name + distribution + parameters), `bounds` (for optimizers), `names`, `int`, `float`,
  `choice`, `bool`, `text`, with defaults and help text.
- First set, seeded from POEM's analysis types (idaholab/POEM, Apache-2.0, `src/poem/templates/`,
  `PoemTemplateInterface.py`) and RAVEN's user-guide decks: Monte Carlo UQ with statistics, sensitivity,
  Latin hypercube design, surrogate (ROM) training with validation, sparse-grid stochastic collocation,
  optimization (gradient descent). Later: genetic algorithm, time-dependent (HistorySet) variants,
  calibration (needs BayCal), workflows from existing data (CSV).
- Each workflow has a rook test that builds it for a small analytic model and runs it.
- Studio: `GET /api/workflows` (catalog and form specs), `POST /api/workflows/{id}` (values -> deck XML,
  validated with the deck validator). Frontend: "New from a workflow" in the deck menu and on the
  empty canvas; gallery by category, then a form, then the deck opens on the canvas with its folder.
- Done: the six templates with rook tests (`tests/framework/InputTemplates/Workflows`, 8 tests), the three
  routes, the gallery and generated form (`webui/frontend/src/shell/Workflows.tsx`), a model scan that
  fills inputs and outputs from the chosen model, and `e2e/workflows.mjs`. A built deck runs from its
  folder through Studio's run route.
- POEM was a reference only (minimum inputs per analysis type; nothing imports or calls it). The set goes
  beyond it (decided 2026-12-19).
- Done 2026-12-20 (local commits on `studio_workflows`, not pushed): genetic algorithm (one objective, or
  NSGA-II for several), Bayesian optimization, surrogate from data (CSV, k-fold cross-validation),
  clustering (k-means, Gaussian mixture), time-dependent UQ and sensitivity (optional time variable:
  HistorySets, statistics at each time). A `data` field kind: the form lists the folder's CSV files with
  their columns (`GET /api/workflows/data`) and fills inputs and outputs. 16 rook tests, 94 form checks,
  25 backend tests, `e2e/workflowData.mjs`.
- RAVEN bugs found on the way, each on its own branch off devel and cherry-picked here (not pushed, no
  issue or PR yet): `fix_ga_default_convergence` (GA and NSGA-II crash without `<convergence>`),
  `fix_datamining_center_labels` (cluster centers and mixture means labelled with the algorithm's index,
  not the samples' renumbered labels; regolds Agglomerative and GaussianMixture).
- Blocked on a decision: limit surface / failure probability and TSA synthetic histories each need a
  second file next to the deck (an External Function goal `.py` returning +1/-1; a HistorySet index CSV).
  Options: templates return extra files that Studio writes with the deck, or RAVEN ships generic helpers.
- Done 2026-12-20: every template ends with a `plot` step whose RAVEN `<Plot>` outputs write PNGs, which
  Studio's Plots dashboard picks up (`WorkflowTemplate._addPlots`): output histograms, input/output
  scatter, design points, model and surrogate at the validation points, cross-validation R2 per fold,
  objective by iteration, Pareto fronts by generation, Bayesian runs colored by objective, clusters with
  centers, and statistics and correlations over time. RAVEN limits: one data object per plotted curve (so
  no model-vs-surrogate parity plot), axis labels at plotSettings for single axes, no viridis.
- Next: results presets in the Results view beyond the deck's PNGs (interactive tables and plots).
- Open: should plugins contribute workflows through the plugin hook (e.g. a plugin's own optimization
  study, BayCal calibration)? Proposed yes, same `STUDIO_API` contract, after the RAVEN set works.

## 7. Plugin input schemas (postponed 2026-12-16)

Some plugins read data files of their own that RAVEN's InputData never sees, so Studio has no schema for
them and the explorers hard-code their structure. Plan, to pick up later:
1. The plugin writes an InputData spec for its data file (every node, type, default, attribute and
   description).
2. The plugin validates each file against the spec when it reads it, and a test checks that every tag
   the reader uses is in the spec and the other way round (the sync guard).
3. The XSD and the manual table are generated from the spec (`InputData.createXSD`), with a check that
   both are current.
4. The plugin hands the spec to Studio through the plugin hook: forms, hover help and validation for
   that file, and the explorer reads its structure from the spec.
5. Later, the reader itself parses through the spec, so there is one source.

RAVEN's own XSDs drift from InputData too (e.g. `developer_tools/XSDSchemas/Samplers.xsd` last changed in
2021). PR idaholab/raven#2558 (InputSpec audit and XSD sync tooling, closes #2554 #2555) is open,
unreviewed and conflicting since 2026-10-05; rebase it first, and reuse its tooling for step 3.
Plugin-specific details are kept in the plugin's own repository, not here.

## 4. Later

- Connect Studio to the language server (completion, hover, diagnostics, cross-references)
  instead of its own XML completion. On hold by choice; PR #2657 must merge first.
- An assistant that assembles a deck or a dashboard on request (json-render or A2UI, local model).
- Plugin-provided views (editing a plugin's own inputs) through the same hooks.

## Open decisions (summary)

1. Decided: the dashboard is the one plots surface, the Outputs work is the Data files tab.
2. Decided: Results is a top-level view.
3. Preview cache location: inside each run folder, or central.
4. Push `raven_studio` onto PR #2556 (force-push rewrites that open PR; confirm first).
5. Upgrade order above.

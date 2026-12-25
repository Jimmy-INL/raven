# RAVEN Studio and the old web UI: what each can borrow from the other

Goal: one app with the best of both. Studio is the base (schema-driven, tested, canvas); the old
web UI's strengths get ported into it, not the other way round.

| App | Branch | Worktree | Run |
|---|---|---|---|
| Old web UI (XML Builder) | `ui-with-templates` (PR #2556) | `~/projects/raven-webui` | `python -m webui.app --mode local --port 8750`, open `/xml-builder` |
| RAVEN Studio | `studio_workflows` (contains `raven_studio`) | `~/projects/raven-studio-workflows` | `python -m webui.backend.app --port 8766` |

Written 2026-12-24 from reading both codebases, not from a hands-on session. Effort is a rough guess:
S = under a day, M = a few days, L = a week or more.

## 1. What Studio should borrow from the old web UI

| # | Capability | Old web UI | Studio today | What to build in Studio | Effort |
|---|---|---|---|---|---|
| 1 | ~~Real-deck snippets~~ | ~~Toolbox snippets cut from real example decks; insert a working block, not a blank one~~ | ~~Palette adds schema-blank entities; example decks open only as a whole deck~~ | ~~"Insert from example" in the palette: blocks taken from user-guide and test decks, searchable by entity type, dropped onto the canvas already filled in~~ | **Done: "From RAVEN's decks" examples on palette cards, Insert / Insert with what it uses** |
| 2 | ~~Create related parts automatically~~ | ~~`autoCreateReferencedEntities` (`app.js` ~2155): when a Step names a Sampler, Optimizer, Model, DataObject or OutStream that does not exist, it creates the block (e.g. `<Samplers>`) if missing, a stub entity with that name and a `TODO: Configure this` comment, and animates the matching toolbox tile into the workflow list. The links are a hard-coded 5-entry map, one direction only (Step to entity)~~ | ~~Creating an entity creates its block, and a new Step joins the run sequence. Wires come from a reference graph built from the schema (`lib/graph.ts`). A dangling reference is flagged in the Inspector, but nothing is created, and adding an entity never suggests its companions~~ | ~~See section 4: a companion graph (schema links plus links mined from RAVEN's own decks). Minimum version: "Create it" on each dangling reference, plus "Create all missing"~~ | **Done (63ed1e7a4, 0d4189daa, 49cfd5cac, fa2660467): Create it / Create all missing, Set type, companion graph** |
| 3 | ~~Jump to the next thing to fill~~ | ~~`TODO_*` placeholders and a Next TODO button that walks them~~ | ~~`blanksOf` finds required blanks and the XML preview marks them, with no deck-wide way to walk them~~ | ~~A deck-wide "Next blank" (top bar and a key) that selects the node, opens the field and focuses it; a count of blanks left beside Validate~~ | **Done (63ed1e7a4): Next blank, F8** |
| 4 | ~~Workflow tracker~~ | ~~A list of the blocks added, in order, removable from the list; animation from toolbox to list~~ | ~~The canvas and Outline show the whole deck, but not what this session added~~ | ~~Skip as a separate list. Keep the idea as a short "added in this session" highlight on the canvas, which undo already supports~~ | **Dropped 2026-12-24 (user): Studio tabs and canvas cover it** |
| 5 | ~~Quick CSV plot~~ | ~~"Plot CSV": choose any output CSV, pick x and y, see a plot at once~~ | ~~Outputs lists CSVs as files; the dashboard shows the plots RAVEN wrote, but you cannot plot a CSV ad hoc~~ | ~~"Plot" on any CSV in Outputs and Results: x/y column pickers, several y, log axes, export the plot~~ | **Done (63ed1e7a4): Plot on every CSV** |
| 6 | ~~Runs and folders as first-class~~ | ~~A filtered list of existing runs, Browse to any folder, Open output folder, open a dashboard by path~~ | ~~Recent runs and Browse exist in the dashboard under Run > Outputs~~ | ~~Build the top-level Results view from `PLAN.md` section 1; add a filter to the runs list and "Reveal folder"~~ | **Done (62b40ea8e): Results view** |
| 7 | ~~Compact dashboards~~ | ~~Server-built compact dashboard of a run's outputs~~ | ~~The dashboard with empty slots replaces it~~ | ~~Nothing to port; the empty-slot dashboard is the chosen design~~ | **Nothing to port** |
| 8 | ~~Launch modes for LAN/HPC~~ | ~~`--mode local/private/public`, aware of SSH tunnels; an environment variable sets the mode~~ | ~~`--host` exists, defaults to 127.0.0.1, with no modes and no guidance~~ | ~~`--mode` with the same meanings, a startup line with the SSH tunnel command, and a warning when bound to 0.0.0.0 (Studio runs decks, so an open port runs code)~~ | **Done (63ed1e7a4): --mode** |
| 9 | ~~Project workspace~~ | ~~API for a project folder's layout (with save), inventory and KPI series~~ | ~~None~~ | ~~Decide first: a generic "project" (a folder of decks and runs) is useful, but the old routes are plugin-specific and belong behind the plugin hooks~~ | **Dropped 2026-12-24 (user): API only in the old UI, no screen** |
| 10 | ~~Density switch~~ | ~~Compact/comfortable density~~ | ~~One density~~ | ~~A density setting in the top bar (tokens already centralize spacing)~~ | **Dropped 2026-12-24 (user): Studio is wide enough** |

Already in Studio, so nothing to port: theme switch (TopBar), XML folding and highlighting
(CodeMirror `basicSetup`), opening example decks (Examples, user-guide decks by chapter).

## 2. What the old web UI could borrow from Studio

Listed for completeness. If Studio is the one app, these stay in Studio and the old UI retires once
section 1 is done.

| # | Capability | Studio | Old web UI today |
|---|---|---|---|
| 1 | Schema from RAVEN itself | Palette, forms, completion and validation from `getInputSpecification`; cannot drift from RAVEN | Hand-written entity lists in `raven_entities.py` |
| 2 | Deck as a graph | Canvas: entities are nodes, references are wires that write the deck; port snapping, wire-filtered quick add, drop-onto-entity wiring | Text and toolbox only |
| 3 | Several views, one deck | Canvas, Outline (drag to reorder steps), XML (completion, live sync), Run; undo/redo across all | One XML text area |
| 4 | Detail levels | Full / Essentials / Guided, with RAVEN's docs under each field | None |
| 5 | Validation | Schema checks, dangling references, ExternalModel source check (`modelcheck.py`); Run validates first | XML well-formedness |
| 6 | Run experience | Streamed log, running step pulses on the canvas, Python environment check, library-version errors explained, "Run anyway" | Run, poll status, show log |
| 7 | Workflow templates | Gallery + form for UQ, sensitivity, DoE, surrogates (also from CSV), sparse grid, optimization, GA / NSGA-II, Bayesian optimization, clustering, time-dependent; templates in RAVEN with rook tests | None |
| 8 | Plugin hooks | Plugins label dashboard plots and draw input explorers (Explore view) through `studio.py` | Plugin knowledge hard-coded in the app |
| 9 | Dashboard | Empty slots you fill, recent runs, Browse | Compact dashboards |
| 10 | Tests | pytest, npm tests, Playwright end-to-end | None |

## 3. Missing from both

- ~~The top-level Results view~~ built 2026-12-24 (62b40ea8e).
- Text and PDF outputs shown inside the dashboard (Studio's Outputs shows them as files).
- Comparing two runs side by side (same plot, two run folders).

## 4. Recommendation: Studio is the target

Port the old web UI's features into Studio, then retire the old UI.

- **Studio is ahead on foundations; the old UI is ahead on features.** Foundations are expensive
  to redo and features are cheap to add. Studio reads its palette, forms and validation from RAVEN's
  own input specs, so it cannot drift as RAVEN changes. The old UI hard-codes its entity lists
  (`raven_entities.py`, the 5-entry map in `autoCreateReferencedEntities`). Studio also has a
  tested React/TS codebase, one deck model with undo across four views, plugin hooks and three test
  layers. The old UI is one 3,600-line vanilla JS file with no tests.
- **Every row of section 1 is a small or medium feature**, and several sit on Studio pieces that
  already exist (dangling-reference issues, `blanksOf`, the Outputs file list). Porting the other
  way means rewriting the old UI.

### What would make it 10x better than both

Merging gives the sum of the two. The jump comes from things neither has:

1. **A companion graph for related parts.** When you add a Sampler, Studio offers (or, on a
   setting, adds) what usually goes with it: its distributions, a DataObject to hold the samples, a
   MultiRun Step wiring them, and a Print. Build the graph from data, not by hand:
   - *must* links from the schema: which settings reference which entity classes (what
     `lib/graph.ts` already reads for ports);
   - *usually* links mined from RAVEN's own decks (test and user-guide decks): how often a
     MonteCarlo sits with a PointSet, a MultiRun and a Print. Rank suggestions by that frequency and
     show it (for example "in N% of decks with a MonteCarlo", N measured).
   This replaces the old UI's 5-entry map. It also works in every direction (add a ROM and you are
   offered its training data and an IOStep), and it stays current when RAVEN changes.
2. **Build, run and look at results in one loop.** A Results view that opens when a run succeeds,
   compares two runs side by side, and links each plot back to the deck node that produced it.
3. **No failed runs from deck mistakes.** A dry-run check that RAVEN would accept the deck: inputs
   exist, variables match between models and DataObjects, ExternalModels match their source (that
   check already exists). The goal is that a deck never fails five minutes into a run.
4. **Provenance on every run.** Commit, seeds, deck snapshot and environment stored with each run,
   so any result can be reproduced or diffed.
5. **Runs on a cluster.** Submit to Slurm from Studio (account, partition, wckey), watch the job,
   pull results back. This keeps heavy work off login nodes.
6. **Start from a study, not a blank deck.** Workflow templates, real-deck snippets (1.1) and Guided
   mode together take a new user from a question to a deck that runs.
7. **One engine with the editor.** The language server (PR #2657) already shares the schema
   service. Completion and validation behave the same in VS Code and in Studio.

### How to measure "10x"

Measure the old UI and today's Studio first, then each release:

| Measure | How |
|---|---|
| Time from a blank page to a deck that runs | Timed task on 3 fixed studies (UQ, optimization, surrogate), first-time and experienced user |
| Deck errors caught before a run, against during it | Seed 20 known mistakes into decks and count where each one is caught |
| Clicks from a finished run to the plot you need | Count on the same 3 studies |
| Related parts added by hand | For the 3 studies, count entities the user had to add that the companion graph could have offered |

Caveat: this recommendation comes from reading both codebases, not from using them. What you like
in the old UI may change which features get ported first.

## 5. Fit with the workflow templates (PLAN.md section 6)

Templates build a whole study; everything ported here works at the level of one entity or one run.
Rules so nothing conflicts:

- **Hook on user adds, never on deck loads.** A template deck arrives through `setDeck`
  (`Workflows.tsx`); palette, quick-add and drop go through `newEntity` + `commit`. Companion
  suggestions and auto-create attach only to the second path, so a template deck is never altered or
  padded with extra entities when it opens.
- **One source of truth for "what goes with what".** The companion graph mines user-guide and test
  decks, and also reads the template skeletons in `ravenframework/InputTemplates/Workflows/` as
  curated examples. When a user's partial deck matches a template's shape, the suggestion is "Finish
  as the *Uncertainty propagation* workflow" (opens the form pre-filled), not a second, different list.
- **Snippets (1.1) are blocks; templates are studies.** Keep two entry points: the palette for
  blocks, the "New from a workflow" gallery for studies. The gallery and form code is reused, not
  duplicated.
- **Results presets live in the Results view.** The planned per-workflow presets (PLAN.md section 6,
  "Next") and the template PNG plots become the default layout of the Results view for decks built
  from a template; a deck built by hand gets the empty-slot dashboard. Design them together.
- **Templates stay complete.** Every template must pass "Next blank" with zero blanks and have no
  dangling references; add both as checks to the existing template tests (16 rook, 94 form checks).

## 6. Done 2026-12-24 (commits fbb4a40c1, 4f9771472, 63ed1e7a4 on `studio_workflows`, not pushed)

| Row | State |
|---|---|
| 1.2 Create missing entities | Done: "Create it" / "Create all missing" on dangling typed references. Plain-name references (`<distribution>`, `<source>`) are not reported as dangling yet, so they get no button |
| 1.3 Next blank | Done: count beside Validate, F8 / Shift F8, focuses the field |
| 1.5 Quick CSV plot | Done: Plot on every CSV in Run > Outputs (uPlot, lazy-loaded) |
| 1.8 Launch modes | Done: `--mode`, `RAVEN_STUDIO_MODE`, SSH tunnel hint, open-port warning |
| Section 4 item 1, companion graph | Done: mined from 819 RAVEN decks; Inspector "Goes with it", hint after adding, "Finish as a workflow" |
| Section 5, templates stay complete | Done: pytest builds all 10 templates and checks references and required settings |
| Found on the way | Studio trimmed `<text> </text>` to `<text/>`, which RAVEN's GeneralPlot fails on (fixed in the parser). RAVEN itself still fails on an empty title `<text/>` (`GeneralPlot.py` ~1055): candidate RAVEN fix |

Checked: backend 106 and frontend 86 tests, the smoke and workflow e2e scripts, and the plugin
checks (dashboard scan byte-identical on 5 folders; input explorers and walkthrough unchanged).

Known limits: the companion hint can place new nodes off screen (no pan); "Finish as a workflow"
fills only the form's choice answers; ranking is by share, so common types (PointSet) lead.


### Later the same day (fa2660467, 62b40ea8e, 30320b506)

| Item | State |
|---|---|
| Results view | Done: key 5, any run folder, Plots (dashboard unchanged) + Data files, Run opens it on success, `?run=` links. The dashboard keeps its own run picker inside (its files must not change), kept in step with Studio's |
| Create it for `<distribution>` / `<function>` | Done; 0 false alarms on the 819 test decks |
| Common types first in "Create it as:" | Done, from the companion counts |
| Off-screen companions | Panned into view |
| Take back a block added by mistake | x on the new block and Remove in the Added panel, until anything else changes |
| Bug fixed | 49cfd5cac raised false "names X but not its type" on resolved plain-name references |

## 7. Proposed order

1. Quick wins: create missing entities (1.2 minimum), Next blank (1.3), launch modes (1.8).
2. Companion graph (section 4, item 1).
3. Results view with ad-hoc CSV plotting (1.5, 1.6, section 3).
4. Real-deck snippets in the palette (1.1).
5. Decisions for you: project workspace (1.9), session tracker (1.4), density (1.10).

Fill in below which rows you want, and in what order:

| Row | Keep? | Priority | Notes |
|---|---|---|---|
| ~~1.1~~ | borrowed | | Done: real-deck blocks in the palette (599 blocks, 252 types) |
| ~~1.2~~ | borrowed | | Done (63ed1e7a4, 0d4189daa, 49cfd5cac, fa2660467): Create it / Create all missing, Set type, companion graph |
| ~~1.3~~ | borrowed | | Done (63ed1e7a4): Next blank, F8 |
| ~~1.4~~ | dropped | | Dropped 2026-12-24 (user): Studio tabs and canvas cover it |
| ~~1.5~~ | borrowed | | Done (63ed1e7a4): Plot on every CSV |
| ~~1.6~~ | borrowed | | Done (62b40ea8e): Results view |
| ~~1.8~~ | borrowed | | Done (63ed1e7a4): --mode |
| ~~1.9~~ | dropped | | Dropped 2026-12-24 (user): API only in the old UI, no screen |
| ~~1.10~~ | dropped | | Dropped 2026-12-24 (user): Studio is wide enough |

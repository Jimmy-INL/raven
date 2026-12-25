# RAVEN Studio

A browser app for building, checking and running RAVEN decks. Everything it knows about RAVEN's
input comes from RAVEN's own InputData specifications (`getInputSpecification`), so the palette,
forms, completion and validation always match the RAVEN it runs next to. Design rationale and
tokens: [DESIGN.md](DESIGN.md).

## Run

```
cd webui/frontend && npm install && npm run build   # once, or after frontend changes
cd ../.. && python -m webui.backend.app             # from the RAVEN root, in RAVEN's environment
```

Open http://127.0.0.1:8765. For frontend work, run the backend and `npm run dev` (Vite proxies
`/api` to the backend).

`--mode` sets where the server listens (default from `RAVEN_STUDIO_MODE`, else `auto`):

| Mode | Binds | Use |
|---|---|---|
| `auto` (default) | 127.0.0.1 | same as `local`, also over SSH |
| `local` | 127.0.0.1 | this machine only; over SSH the startup line prints the `ssh -L` tunnel command |
| `private` | 0.0.0.0 | a trusted network |
| `public` | 0.0.0.0 | only behind an authenticating proxy |

An explicit `--host` overrides the mode; `--port` sets the port. Studio runs RAVEN decks and Python
models, so anyone who can reach the port can run code on the machine as you; the server prints a
warning whenever it listens beyond loopback.

## Views

All views edit one deck; undo/redo (Cmd Z / Cmd Shift Z) covers every edit. Keys 1-5 switch views
(6: Explore, while a plugin input file is open).

- **Canvas** (default): every named entity is a node; every reference between entities is a wire.
  Read ports sit on a node's left edge (a Step's Input/Model/Sampler, a Sampler's distributions),
  write ports on its right (a Step's Output/SolutionExport); each node also has an output socket
  that anything reading it plugs into.
  - Drag from a port or socket to wire. The wire snaps to the nearest port that accepts it and says
    what it will write (`sample / Model = projectile`); ports that cannot take it dim.
  - Release a wire on empty canvas to get only the entity types that fit that wire.
  - Drag a palette card onto the canvas to add an entity where you drop it, or onto an entity to
    add it already wired (drop a Print on a PointSet and it gets `source = that PointSet`).
  - Select a wire and press Delete (or the scissors) to remove the reference from the deck.
  - Every drag has a click alternative: Enter or double-click on a palette card adds it, the
    inspector's Connections list wires and unwires from menus.
- **Outline**: the deck block by block, with the run sequence reorderable by drag.
- **XML**: the raw deck with completion from the schema; edits flow back to the canvas as you type.
- **Run**: runs RAVEN on the deck (from the deck's own folder, so relative paths work), streams the
  log, and marks each step as it starts. The running step pulses on the canvas and its wires flow.
  A run that finishes cleanly opens in Results (a toast leads back to the log); a failed one stays on
  the log. "Open in Results" shows a run's outputs at any time.
- **Results**: what a run produced, for any run folder; looking at it never changes the deck. The run
  bar says which folder is shown, how it got there (this Studio run, this deck's last run, a recent
  run, browsed, a link) and which deck wrote it, and warns when that is not the open deck. **Plots** is
  the output dashboard (empty slots per kind of plot, animations, interactive HTML); **Data files**
  lists every output (CSV, text, PDF) with a quick plot of printed CSVs. `?run=<folder>` opens Results
  on a folder; the last folder viewed is remembered per deck.

**Detail level** (top bar): *Full* (default) shows every setting RAVEN accepts; *Essentials* shows
required and already-set settings; *Guided* adds RAVEN's documentation under every field.

**Validate** parses each entity with the spec RAVEN uses and reports errors on the entity. Entities
RAVEN still reads with hand-written XML code (e.g. Files, DataObjects, GeneralPlot) are counted but
can only be checked by running RAVEN. Live checks (required fields, required Step connections,
references to names not in the deck) need no server call and show on the nodes as you edit.

## API

| Route | Purpose |
|---|---|
| `GET /api/schema/blocks` | blocks, entity types, subTypes and one-line summaries |
| `GET /api/schema/entity/{block}/{entity}?subType=` | full spec of one entity (docs as Markdown) |
| `GET /api/schema/block/{block}` | spec of a settings block (RunInfo) |
| `GET /api/schema/errors` | entities whose spec RAVEN cannot build |
| `POST /api/deck/validate` | `{xml, workingDir?}` -> errors with node paths |
| `GET /api/examples`, `GET /api/examples/{id}` | RAVEN user-guide decks, with their folder |
| `POST /api/runs`, `GET /api/runs`, `GET /api/runs/{id}?offset=`, `POST /api/runs/{id}/stop` | run RAVEN and follow it |
| `GET /api/results/runs`, `/dirs`, `/scan`, `/file?root=&path=` | the output dashboard: recent run folders, browsing, figures, one file |
| `GET /api/results/files?run=`, `GET /api/results/csv?run=&path=&maxRows=` | Results > Data files: outputs of any folder, a CSV thinned for plotting (read-only; nothing outside the folder) |

`RAVEN_STUDIO_RUNS` sets where run logs go (default `webui_runs/`); `RAVEN_STUDIO_LAUNCHER` replaces
`raven_framework` (a site wrapper, or `tests/webui/fake_raven.sh` in tests).

## Tests

- Backend: `python -m pytest tests/webui`
- Deck and graph model: `cd webui/frontend && npm test`
- In a browser (Playwright; backend running): `node e2e/smoke.mjs http://127.0.0.1:8765 <out-dir>`
  drives the canvas (palette drop, wire drawing, drop-onto wiring, views, validate) and saves
  screenshots; `e2e/live.mjs` does the same for a run.

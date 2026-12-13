# RAVEN Studio: design system

The source of truth for how RAVEN Studio looks, moves, and reads. Tokens live in
`frontend/src/styles/tokens.css`; this file says why they are what they are.

## Who it is for

One deck, three ways to see it, one detail-level setting:

| Setting | Who | What changes |
|---|---|---|
| **Full** (default) | power users, RAVEN developers | every attribute and sub-node the spec allows, types, defaults, raw paths |
| **Essentials** | daily users | required fields and the ones already set; the rest behind "Show all" |
| **Guided** | learners, casual users | Essentials plus the spec's explanation under each field and a next-step coach |

Modes: **Canvas** (default; the whole deck as a live graph), **Outline** (tree + form),
**XML** (raw text with schema completion), and the **Run** console. All edit the same deck.

## Direction: "control room at the reactor pool"

RAVEN lives next to reactor physics. The one color that belongs to that world is
**Cherenkov blue**, the glow of a reactor pool. It is the only saturated accent in the
chrome and it means one thing: *the thing you are acting on* (selection, focus, the live
connection, the primary action). Everything else is quiet instrument-panel neutral.

The memorable element is the **canvas**: entities as instrument modules with ports on
their edges, wired by glowing data lines. Drag and drop is where the boldness is spent;
the rest of the chrome stays disciplined.

## Color

| Token | Light | Dark | Role |
|---|---|---|---|
| `--paper` | `#F3F6F8` | `#0A1420` | app background (cool, never cream, never pure black) |
| `--panel` | `#FFFFFF` | `#0F1C2B` | panels, nodes |
| `--ink` | `#0E1A26` | `#E4ECF3` | text |
| `--ink-2` | `#4A5B6B` | `#93A4B5` | secondary text (4.5:1 on both papers) |
| `--line` | `#D9E1E8` | `#1F3044` | hairlines |
| `--cherenkov` | `#1C6FF8` | `#4C9AFF` | the one accent: selection, focus, live wire, primary |
| `--ok` / `--warn` / `--bad` | `#13804B` / `#B26A00` / `#C8283C` | brighter in dark | validation only |

**Block hues** encode the RAVEN block an entity belongs to, so a glance at the canvas
tells you what is what. They are used as a 3px node rail, port dots and wire tint,
never as large fills:

| Block | Hue | | Block | Hue |
|---|---|---|---|---|
| Steps | indigo `#5B5BD6` | | Distributions | violet `#8E4EC6` |
| Samplers | teal `#0E8C8C` | | DataObjects | slate-blue `#3E6A9E` |
| Optimizers | magenta `#C2298A` | | OutStreams | green `#2F8A3E` |
| Models | amber `#C26A0A` | | Functions, Metrics, Files, Databases | stone `#6B7785` |

## Type

- **Archivo** (variable width + weight): UI and headings. Its width axis lets node
  titles condense instead of truncating, and gives headings an engineered, instrument
  feel. Sentence case everywhere; no all-caps labels.
- **Fira Code**: only for things that *are* code: XML, tag names, entity names,
  attribute values, log lines.

Scale (1.2 minor third, 14px base for a dense tool): 11.7 / 14 / 16.8 / 20.2 / 24.2.

## Motion

Motion answers an action; nothing moves on its own except a running job's progress.

- Springs for anything the hand moves (drag, drop, snap): stiffness 520, damping 34.
- 160ms ease-out for state changes (hover, selection); exits faster than entrances.
- Drag ghost lifts (scale 1.04, deeper shadow, slight tilt toward the motion),
  compatible ports glow, incompatible ones dim, and a drop lands with a spring settle.
- Live wire: a flowing dash along the edge while data moves through it (during runs).
- `prefers-reduced-motion`: every spring becomes an instant state change.

## Rules

- Every drag has a click or keyboard alternative (WCAG 2.2 "dragging movements"):
  palette items insert on Enter / click, connections can be made from the inspector.
- Visible focus ring (2px Cherenkov, 2px offset) on everything focusable.
- SVG icons only (Lucide), always with a text label or `aria-label`.
- Errors say what is wrong and how to fix it, next to the field.

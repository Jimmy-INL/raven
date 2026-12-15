// Regenerate: node webui/brand/generate.mjs webui/frontend/public/brand
// RAVEN Studio emblem generator: a faceted (low-poly) raven perched on a Studio wire.
// Facets are shaded from a 3D normal (each vertex has a height), so the light is consistent.
import { writeFileSync, mkdirSync } from 'node:fs'
const OUT = process.argv[2] ?? '.'
mkdirSync(OUT, { recursive: true })

// ---- geometry (512 box; x right, y down; z = height toward the viewer) ----
// Silhouette follows RAVEN's official logo (doc/misc/RAVEN_Logo.png): tail tip low left, steep back,
// crown top right, long wedge beak pointing right, round breast down to the perch.
const P = {
  // outline, clockwise from the tail tip
  T0: [40, 392, 0],   T1: [92, 352, 0],   T2: [150, 290, 0],  T3: [204, 212, 0],  T4: [250, 150, 0],
  T5: [292, 98, 0],   T6: [332, 74, 0],   T7: [372, 78, 0],   BK: [474, 112, 0],  BL: [404, 136, 0],
  CH: [364, 148, 0],  TH: [378, 182, 0],  BR: [380, 242, 0],  BE: [356, 306, 0],  LG: [312, 350, 0],
  VN: [262, 366, 0],  UT: [196, 380, 0],  TL: [120, 410, 0],  TT: [58, 412, 0],
  // interior ridges (raised)
  HD: [336, 108, 40], BM: [404, 118, 18], NK: [322, 150, 54], SH: [282, 184, 64], CB: [330, 222, 72],
  BB: [334, 286, 56], MW: [242, 262, 70], LW: [198, 318, 46], TB: [126, 368, 22], RB: [276, 332, 40],
}
const BODY = [
  // beak (upper and lower mandible)
  ['T7', 'BK', 'BM'], ['BM', 'BK', 'BL'], ['T7', 'BM', 'HD'], ['HD', 'BM', 'BL'], ['HD', 'BL', 'CH'],
  // head and crown
  ['T6', 'T7', 'HD'], ['T5', 'T6', 'HD'], ['T5', 'HD', 'NK'], ['HD', 'CH', 'NK'], ['CH', 'TH', 'NK'],
  // neck, throat, breast
  ['T4', 'T5', 'NK'], ['T4', 'NK', 'SH'], ['NK', 'TH', 'CB'], ['NK', 'CB', 'SH'], ['TH', 'BR', 'CB'],
  ['CB', 'BR', 'BB'], ['BR', 'BE', 'BB'], ['BB', 'BE', 'LG'], ['BB', 'LG', 'RB'], ['RB', 'LG', 'VN'],
  // back and flank
  ['T3', 'T4', 'SH'], ['T3', 'SH', 'MW'], ['SH', 'CB', 'MW'], ['MW', 'CB', 'BB'], ['MW', 'BB', 'RB'],
  ['T2', 'T3', 'MW'], ['T2', 'MW', 'LW'], ['LW', 'MW', 'RB'], ['LW', 'RB', 'VN'], ['LW', 'VN', 'UT'],
  // tail
  ['T1', 'T2', 'LW'], ['T1', 'LW', 'TB'], ['TB', 'LW', 'UT'], ['TB', 'UT', 'TL'], ['T0', 'T1', 'TB'],
  ['T0', 'TB', 'TT'], ['TT', 'TB', 'TL'],
]
// folded wing: a raised plate over the back with three primary feathers reaching to the tail
const Wg = {
  w1: [262, 176, 78], w2: [322, 214, 80], w3: [328, 270, 70], w4: [292, 318, 60], w5: [220, 346, 44],
  p1: [168, 360, 34], p2: [178, 344, 40], p3: [128, 376, 26], p4: [140, 360, 32], p5: [92, 392, 16],
  w8: [196, 238, 82], w9: [272, 236, 92], w10: [236, 300, 74],
}
const WING = [
  ['w1', 'w2', 'w9'], ['w2', 'w3', 'w9'], ['w9', 'w3', 'w10'], ['w3', 'w4', 'w10'], ['w4', 'w5', 'w10'],
  ['w1', 'w9', 'w8'], ['w8', 'w9', 'w10'],
  // primaries: each feather a long sliver, overlapping toward the tail
  ['w10', 'w5', 'p2'], ['w5', 'p1', 'p2'], ['w8', 'w10', 'p2'], ['w8', 'p2', 'p4'], ['p2', 'p1', 'p4'],
  ['p1', 'p3', 'p4'], ['w8', 'p4', 'p5'], ['p4', 'p3', 'p5'],
]
// throat hackles: the shaggy raven throat, three short spikes
const HACKLES = [[[366, 140, 0], [356, 158, 14], [374, 160, 0]], [[374, 160, 0], [360, 176, 14], [378, 182, 0]], [[378, 182, 0], [364, 198, 12], [380, 206, 0]]]
// ---- shading ----
const L = norm([-0.55, 0.62, 0.56])      // upper left, toward the viewer (y up)
function norm(v) { const l = Math.hypot(...v); return v.map(c => c / l) }
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
const RAMP = [[0, [10, 20, 32]], [0.4, [22, 40, 60]], [0.66, [40, 66, 94]], [0.86, [78, 108, 140]], [1, [160, 186, 212]]]
function rampAt(t) {
  t = Math.max(0, Math.min(1, t))
  for (let i = 1; i < RAMP.length; i++) if (t <= RAMP[i][0]) {
    const [t0, c0] = RAMP[i - 1], [t1, c1] = RAMP[i], k = (t - t0) / (t1 - t0)
    return `rgb(${c0.map((c, j) => Math.round(c + (c1[j] - c) * k)).join(',')})`
  }
  return 'rgb(214,230,245)'
}
function shade(a, b, c, lift = 0) {
  // work in a right-handed frame: x right, y UP (screen y flipped), z toward the viewer
  const up = v => [v[0], -v[1], v[2]]
  let n = norm(cross(sub(up(b), up(a)), sub(up(c), up(a))))
  if (n[2] < 0) n = n.map(v => -v)            // every facet faces the viewer
  const d = Math.max(0, n[0] * L[0] + n[1] * L[1] + n[2] * L[2])
  return rampAt(0.04 + 0.96 * Math.pow(d, 2.2) + lift)
}
const pts = tri => tri.map(p => `${p[0]},${p[1]}`).join(' ')
function facets(list, table, lift = 0, cls = '') {
  return list.map(t => { const v = t.map(k => table[k]); return `<polygon points="${pts(v)}" fill="${shade(...v, lift)}"${cls ? ` class="${cls}"` : ''}/>` }).join('')
}

// ---- parts ----
const outline = ['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'BK', 'BL', 'CH', 'TH', 'BR', 'BE', 'LG', 'VN', 'UT', 'TL', 'TT'].map(k => P[k])
const wingOutline = ['w1', 'w2', 'w3', 'w4', 'w5', 'p1', 'p3', 'p5', 'w8'].map(k => Wg[k])
const seam = '#0A1420'
const body = facets(BODY, P)
const wing = facets(WING, Wg, 0.04)
const hackles = HACKLES.map(v => `<polygon points="${pts(v)}" fill="${shade(...v, -0.05)}"/>`).join('')
// seams: every facet edge, hairline, so the shell reads as plates
const edges = new Set()
for (const [list, table] of [[BODY, P], [WING, Wg]]) for (const t of list) for (let i = 0; i < 3; i++) {
  const a = table[t[i]], b = table[t[(i + 1) % 3]]
  const key = [a, b].map(p => p.join(',')).sort().join('|')
  edges.add(key)
}
const seams = [...edges].map(k => { const [a, b] = k.split('|').map(s => s.split(',').map(Number)); return `M${a[0]} ${a[1]}L${b[0]} ${b[1]}` }).join('')
// circuit traces along wing seams, ending on solder pads
// each trace: [x, y] points; 45-degree routing, like a board
const traces = [
  [[300, 214], [270, 244], [270, 280], [214, 336], [176, 352]],   // along the first primary
  [[318, 252], [290, 280], [290, 300], [246, 344]],               // second
  [[254, 214], [226, 242], [226, 286], [170, 342], [136, 362]],   // third, longest
]
const tracePath = traces.map(t => 'M' + t.map(p => `${p[0]} ${p[1]}`).join('L')).join('')
// rim light: the cool edge on the shadow side that separates a dark bird from a dark ground
const RIM = [P.CH, P.TH, P.BR, P.BE, P.LG, P.VN, P.UT, P.TL]
const rimPath = `<linearGradient id="rim" gradientUnits="userSpaceOnUse" x1="${P.CH[0]}" y1="${P.CH[1]}" x2="${P.TL[0]}" y2="${P.TL[1]}">` +
  `<stop offset="0" stop-color="#4C9AFF" stop-opacity="0"/><stop offset="0.12" stop-color="#4C9AFF" stop-opacity="0.95"/>` +
  `<stop offset="0.7" stop-color="#4C9AFF" stop-opacity="0.7"/><stop offset="1" stop-color="#4C9AFF" stop-opacity="0"/></linearGradient>` +
  `<path d="M${RIM.map(p => `${p[0]} ${p[1]}`).join('L')}" fill="none" stroke="url(#rim)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`
// specular ridges: the crest lines that catch the light (crown, beak top, back, wing leading edge)
const RIDGES = [
  [P.T5, P.T6, P.T7, P.BK],                 // crown into the upper mandible
  [P.T3, P.T4, P.T5],                       // back of the neck
  [Wg.w8, Wg.w1, Wg.w2],                    // wing leading edge
  [P.T1, P.T2],                             // top of the tail
]
const beakSplit = `<path d="M${P.BK[0] - 4} ${P.BK[1] + 1}L${P.BM[0]} ${P.BM[1] + 7}L${P.CH[0] + 8} ${P.CH[1] - 6}" fill="none" stroke="#04090F" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>` +
  `<path d="M${P.BK[0] - 4} ${P.BK[1] + 1}L${P.BM[0]} ${P.BM[1] + 7}" fill="none" stroke="#4C9AFF" stroke-width="1.1" stroke-opacity="0.55" stroke-linecap="round" transform="translate(0 2.6)"/>` +
  `<path d="M372 98L392 102L388 108L370 104Z" fill="#2A4058" stroke="#8FB5DC" stroke-width="1"/>`
const ridgePaths = RIDGES.map((r, i) => {
  const a = r[0], b = r[r.length - 1]
  return `<linearGradient id="rg${i}" gradientUnits="userSpaceOnUse" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}">` +
    `<stop offset="0" stop-color="#DCEBFA" stop-opacity="0"/><stop offset="0.18" stop-color="#DCEBFA" stop-opacity="0.9"/>` +
    `<stop offset="0.82" stop-color="#DCEBFA" stop-opacity="0.9"/><stop offset="1" stop-color="#DCEBFA" stop-opacity="0"/></linearGradient>` +
    `<path d="M${r.map(p => `${p[0]} ${p[1]}`).join('L')}" fill="none" stroke="url(#rg${i})" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>`
}).join('')
const pads = traces.flatMap(t => [t[0], t[t.length - 1]])
// legs and feet, on the wire
const WIRE_Y = 436
const LEGS = [[284, 338, 276], [318, 328, 316]]
const top = WIRE_Y - 9
// a toe arcs over the wire; its claw curls down the near face of the wire and ends on it
const toe = (x1, dx, up, w) => `<path d="M${x1} ${top}Q${x1 + dx * 0.6} ${top - up} ${x1 + dx} ${WIRE_Y - 3}Q${x1 + dx + Math.sign(dx) * 2} ${WIRE_Y} ${x1 + dx + Math.sign(dx) * 0.5} ${WIRE_Y + 2.5}" fill="none" stroke="#8FB5DC" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round"/>`
// under the bird: tarsus (the thigh tucks up under the belly) and the knee joint
const legs = LEGS.map(([x0, y0, x1]) => {
  const knee = [(x0 + x1) / 2, (y0 + WIRE_Y) / 2 - 4]
  return `<path d="M${x0 - 5} ${y0 - 6}L${x0 + 5} ${y0 - 6}L${x1 + 3.5} ${top}L${x1 - 3.5} ${top}Z" fill="#3E6A9E"/>` +
    `<path d="M${x0 + 5} ${y0 - 6}L${x1 + 3.5} ${top}" stroke="#8FB5DC" stroke-width="1.4"/>` +
    `<circle cx="${knee[0]}" cy="${knee[1]}" r="4.6" fill="#08111B" stroke="#8FB5DC" stroke-width="1.6"/><circle cx="${knee[0]}" cy="${knee[1]}" r="1.4" fill="#4C9AFF"/>`
}).join('')
// over the wire: the foot (ankle ball, three toes forward, one back)
const feet = LEGS.map(([, , x1]) => toe(x1, -15, 4, 3.6) + toe(x1, 13, 6, 3.6) + toe(x1, 22, 2, 3.2) +
  `<circle cx="${x1}" cy="${top}" r="3.6" fill="#3E6A9E" stroke="#8FB5DC" stroke-width="1.3"/>`).join('')

function emblem({ size = 512, detail = true, badge = true } = {}) {
  const defs = `<defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0.4" y2="1"><stop offset="0" stop-color="#13263B"/><stop offset="1" stop-color="#08111B"/></linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="#FFFFFF"/><stop offset="0.28" stop-color="#9CC8FF"/><stop offset="0.6" stop-color="#4C9AFF" stop-opacity="0.55"/><stop offset="1" stop-color="#4C9AFF" stop-opacity="0"/></radialGradient>
    <radialGradient id="halo" cx="0.5" cy="0.5" r="0.5"><stop offset="0" stop-color="#4C9AFF" stop-opacity="0.22"/><stop offset="1" stop-color="#4C9AFF" stop-opacity="0"/></radialGradient>
    <pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse"><circle cx="12" cy="12" r="1.3" fill="#1F3044"/></pattern>
    <clipPath id="card"><rect x="0" y="0" width="512" height="512" rx="116"/></clipPath>
  </defs>`
  const card = badge ? `<g clip-path="url(#card)"><rect width="512" height="512" fill="url(#bg)"/>${detail ? '<rect width="512" height="512" fill="url(#dots)" opacity="0.9"/>' : ''}<circle cx="300" cy="210" r="230" fill="url(#halo)"/></g>
    <rect x="1.5" y="1.5" width="509" height="509" rx="114.5" fill="none" stroke="#2A4058" stroke-width="3"/>` : ''
  const wire = `<path d="M150 ${WIRE_Y}H440" stroke="#4C9AFF" stroke-width="${detail ? 7 : 16}" stroke-linecap="round"/>
    <circle cx="150" cy="${WIRE_Y}" r="${detail ? 13 : 22}" fill="#08111B" stroke="#4C9AFF" stroke-width="${detail ? 6 : 12}"/>
    <circle cx="440" cy="${WIRE_Y}" r="${detail ? 13 : 22}" fill="#4C9AFF"/>`
  const eye = `<circle cx="344" cy="122" r="16" fill="#1F3044"/><circle cx="344" cy="122" r="16" fill="none" stroke="#8FB5DC" stroke-width="1.6"/>
    ${[0, 90, 180, 270].map(a => `<circle cx="${344 + 13 * Math.cos(a * Math.PI / 180 + 0.78)}" cy="${122 + 13 * Math.sin(a * Math.PI / 180 + 0.78)}" r="1.3" fill="#8FB5DC"/>`).join('')}
    <circle cx="344" cy="122" r="10.5" fill="#08111B"/><circle cx="344" cy="122" r="8.5" fill="none" stroke="#4C9AFF" stroke-width="2.2"/>
    <circle cx="344" cy="122" r="22" fill="url(#glow)"/><circle cx="344" cy="122" r="3.6" fill="#FFFFFF"/>`
  const bird = detail
    ? `${body}${hackles}${wing}<path d="${seams}" stroke="${seam}" stroke-width="1.6" stroke-opacity="0.55" fill="none" stroke-linejoin="round"/>
       <path d="${tracePath}" stroke="#4C9AFF" stroke-width="2.6" fill="none" stroke-linejoin="miter" stroke-linecap="round" opacity="0.95"/>
       ${pads.map(p => `<circle cx="${p[0]}" cy="${p[1]}" r="4.2" fill="#08111B" stroke="#4C9AFF" stroke-width="2.2"/>`).join('')}
       <path d="M${outline.map(p => `${p[0]} ${p[1]}`).join('L')}Z" fill="none" stroke="${seam}" stroke-width="2.5" stroke-linejoin="round" opacity="0.8"/>${rimPath}${ridgePaths}${beakSplit}`
    : `<linearGradient id="steel" x1="0.15" y1="0" x2="0.7" y2="1"><stop offset="0" stop-color="#3B5F86"/><stop offset="0.55" stop-color="#1A3046"/><stop offset="1" stop-color="#0E1C2B"/></linearGradient>
       <path d="M${outline.map(p => `${p[0]} ${p[1]}`).join('L')}Z" fill="url(#steel)"/>
       <path d="M${wingOutline.map(p => `${p[0]} ${p[1]}`).join('L')}Z" fill="#0B1724"/>
       <path d="M${[P.T1, P.T2, P.T3, P.T4, P.T5, P.T6, P.T7, P.BK].map(p => `${p[0]} ${p[1]}`).join('L')}" fill="none" stroke="#9CC8FF" stroke-width="12" stroke-linejoin="round" stroke-linecap="round"/>
       <path d="M${[P.TH, P.BR, P.BE, P.LG].map(p => `${p[0]} ${p[1]}`).join('L')}" fill="none" stroke="#4C9AFF" stroke-width="9" stroke-linejoin="round" stroke-linecap="round"/>
       <path d="M${P.BK[0] - 8} ${P.BK[1] + 3}L${P.BM[0]} ${P.BM[1] + 9}" stroke="#04090F" stroke-width="7" stroke-linecap="round"/>`
  const eyeSmall = `<circle cx="344" cy="122" r="22" fill="#08111B"/><circle cx="344" cy="122" r="14" fill="#4C9AFF"/><circle cx="344" cy="122" r="5.5" fill="#FFFFFF"/>`
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="${size}" height="${size}" role="img" aria-label="RAVEN Studio">${defs}${card}
    <g transform="translate(256 ${detail ? 260 : 262}) scale(${!badge ? 0.96 : detail ? 0.84 : 0.98}) translate(-259 -258)">${detail ? legs : ''}${bird}${wire}${detail ? feet : ''}${detail ? eye : eyeSmall}</g></svg>`
}

// favicon / top-bar glyph: one solid pale raven (same outline) on the dark tile, eye punched in blue;
// at 16-24 px only silhouette contrast survives
function glyph({ size = 512, tile = true } = {}) {
  const o = outline.map(p => `${p[0]} ${p[1]}`).join('L')
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="${size}" height="${size}" role="img" aria-label="RAVEN Studio">
    ${tile ? '<rect width="512" height="512" rx="112" fill="#0F1C2B"/>' : ''}
    <g transform="translate(256 252) scale(${tile ? 1.02 : 1.12}) translate(-259 -250)">
      <path d="M${o}Z" fill="${tile ? '#DCEBFA' : 'currentColor'}"/>
      <path d="M${P.BK[0] - 8} ${P.BK[1] + 3}L${P.BM[0]} ${P.BM[1] + 9}" stroke="${tile ? '#0F1C2B' : 'var(--glyph-cut, #fff)'}" stroke-width="9" stroke-linecap="round"/>
      <circle cx="344" cy="122" r="24" fill="${tile ? '#0F1C2B' : 'var(--glyph-cut, #fff)'}"/><circle cx="344" cy="122" r="15" fill="#4C9AFF"/>
      <path d="M150 436H440" stroke="#4C9AFF" stroke-width="22" stroke-linecap="round"/>
    </g></svg>`
}
writeFileSync(`${OUT}/raven-studio-glyph.svg`, glyph())
writeFileSync(`${OUT}/raven-studio-glyph-bare.svg`, glyph({ tile: false }))
writeFileSync(`${OUT}/raven-studio-emblem.svg`, emblem({ detail: true }))
writeFileSync(`${OUT}/raven-studio-mark.svg`, emblem({ detail: false }))
writeFileSync(`${OUT}/raven-studio-emblem-nobadge.svg`, emblem({ detail: true, badge: false }))
console.log('wrote', OUT)

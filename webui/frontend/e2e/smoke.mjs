// Drive RAVEN Studio in a real browser: open an example, drag from the palette, draw a wire,
// switch modes; screenshots to OUT. Usage: node e2e/smoke.mjs http://127.0.0.1:8771 OUT [theme]
import { chromium } from 'playwright'
const [url, out, theme = 'light'] = process.argv.slice(2)
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1512, height: 920 }, deviceScaleFactor: 2, colorScheme: theme })
const errors = []
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
page.on('pageerror', e => errors.push(String(e)))
await page.addInitScript(t => localStorage.setItem('studio.theme', t), theme)
await page.goto(url)
await page.waitForSelector('text=Add to deck')
await page.waitForTimeout(1200)
await page.screenshot({ path: `${out}/01-empty-${theme}.png` })

// open an example
await page.getByRole('button', { name: 'untitled.xml' }).click()
await page.getByRole('menuitem', { name: 'Open a guide example' }).click()
await page.waitForSelector('text=Open a guide example')
await page.waitForTimeout(500)
await page.screenshot({ path: `${out}/02-examples-${theme}.png` })
await page.getByRole('button', { name: /^Forward sampling montecarlo/i }).first().click()
await page.waitForTimeout(1800)
await page.screenshot({ path: `${out}/03-canvas-${theme}.png` })

// select the sampler
await page.locator('.react-flow__node', { hasText: 'monteCarlo' }).first().click()
await page.waitForTimeout(500)
await page.screenshot({ path: `${out}/04-selected-${theme}.png` })

// drag a Uniform distribution from the palette onto the canvas, mid-drag screenshot (the palette
// starts folded; a search opens the folders holding its matches)
await page.getByLabel('Search entity types').fill('Uniform')
await page.waitForTimeout(300)
const card = page.getByRole('button', { name: 'Add Uniform (Distributions)' })
const cb = await card.boundingBox()
await page.mouse.move(cb.x + 40, cb.y + 10)
await page.mouse.down()
const pane = await page.locator('[data-canvas]').boundingBox()
const tx = pane.x + pane.width * 0.45, ty = pane.y + pane.height - 120
for (let i = 1; i <= 24; i++) { await page.mouse.move(cb.x + 40 + (tx - cb.x - 40) * i / 24, cb.y + 10 + (ty - cb.y - 10) * i / 24); await page.waitForTimeout(16) }
await page.waitForTimeout(200)
await page.screenshot({ path: `${out}/05-dragging-${theme}.png` })
await page.mouse.up()
await page.waitForTimeout(900)
await page.screenshot({ path: `${out}/06-dropped-${theme}.png` })

// draw a wire from the new distribution's socket to the sampler's distributions port, mid-draw screenshot
const newNode = page.locator('.react-flow__node').filter({ has: page.getByText('uniform', { exact: true }) }).first()
const out1 = newNode.locator('.react-flow__handle[data-handleid="out"]')
const ob = await out1.boundingBox()
const port = page.locator('.react-flow__node', { hasText: 'monteCarlo' }).first().locator('.react-flow__handle[data-handleid="port:distribution"]')
const pb = await port.boundingBox()
await page.mouse.move(ob.x + ob.width / 2, ob.y + ob.height / 2)
await page.mouse.down()
for (let i = 1; i <= 30; i++) { await page.mouse.move(ob.x + (pb.x - ob.x) * i / 30 + 30, ob.y + (pb.y - ob.y) * i / 30 + 18); await page.waitForTimeout(16) }
await page.waitForTimeout(250)
await page.screenshot({ path: `${out}/07-wiring-${theme}.png` })
await page.mouse.up()
await page.waitForTimeout(700)
await page.screenshot({ path: `${out}/08-wired-${theme}.png` })

// drop a Print onto the "samples" PointSet: it should be created already wired (source = samples)
await page.getByLabel('Search entity types').fill('Print')
await page.waitForTimeout(300)
const print = page.getByRole('button', { name: 'Add Print (OutStreams)' })
const prb = await print.boundingBox()
const tgt = await page.locator('.react-flow__node').filter({ has: page.getByText('histories', { exact: true }) }).first().boundingBox()
await page.mouse.move(prb.x + 40, prb.y + 8); await page.mouse.down()
for (let i = 1; i <= 24; i++) { await page.mouse.move(prb.x + 40 + (tgt.x + 60 - prb.x - 40) * i / 24, prb.y + 8 + (tgt.y + 20 - prb.y - 8) * i / 24); await page.waitForTimeout(16) }
await page.waitForTimeout(250)
await page.screenshot({ path: `${out}/08b-drop-onto-${theme}.png` })
await page.mouse.up()
await page.waitForTimeout(150)
await page.screenshot({ path: `${out}/08c-landing-${theme}.png` })
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/08d-landed-${theme}.png` })

for (const [m, n] of [['Outline', '09-outline'], ['XML', '10-xml']]) {
  await page.getByRole('button', { name: m, exact: true }).click()
  await page.waitForTimeout(1200)
  await page.screenshot({ path: `${out}/${n}-${theme}.png` })
}
await page.getByRole('button', { name: 'Canvas', exact: true }).click()
await page.waitForTimeout(600)
await page.getByRole('button', { name: /Validate/ }).click()
await page.waitForTimeout(4000)
await page.screenshot({ path: `${out}/11-validated-${theme}.png` })
console.log(JSON.stringify({ errors: errors.slice(0, 20) }, null, 1))
await browser.close()

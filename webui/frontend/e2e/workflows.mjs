// Drive the workflow gallery in a real browser: open it from the empty canvas, point it at a folder with
// a model, let the model scan fill the inputs and outputs, create the deck, and check it lands on the
// canvas and validates. Screenshots to OUT.
// Usage: [PW_CHANNEL=chrome] node e2e/workflows.mjs http://127.0.0.1:8776 OUT FOLDER [theme]   (FOLDER holds ishigami.py)
import { chromium } from 'playwright'
const [url, out, folder, theme = 'light'] = process.argv.slice(2)
// PW_CHANNEL=chrome uses the installed Google Chrome instead of Playwright's own browser
const browser = await chromium.launch({ channel: process.env.PW_CHANNEL || undefined })
const page = await browser.newPage({ viewport: { width: 1512, height: 920 }, deviceScaleFactor: 2, colorScheme: theme })
const errors = []
// the deliberately wrong answer below comes back as HTTP 422, which the browser logs; nothing else may
page.on('console', m => { if (m.type() === 'error' && !/status of 422/.test(m.text())) errors.push(m.text()) })
page.on('pageerror', e => errors.push(String(e)))
await page.addInitScript(t => localStorage.setItem('studio.theme', t), theme)
await page.goto(url)
await page.waitForSelector('text=Add to deck')
await page.waitForTimeout(800)
await page.screenshot({ path: `${out}/w01-empty-${theme}.png` })

// the gallery, from the empty canvas
await page.getByRole('button', { name: 'Start from a workflow' }).click()
await page.waitForSelector('role=dialog[name="Start from a workflow"]')
await page.waitForTimeout(500)
await page.screenshot({ path: `${out}/w02-gallery-${theme}.png` })

// the deck folder, then the model: the scan fills the inputs and outputs
await page.getByLabel('Deck folder').fill(folder)
await page.waitForTimeout(900)
await page.getByLabel('Model file').fill('ishigami.py')
await page.waitForTimeout(400)
const names = await page.locator('input[aria-label$="name"]').evaluateAll(els => els.map(e => e.value))
const outputs = await page.getByLabel('Model outputs').inputValue()
if (names.join(',') !== 'x1,x2,x3' || outputs !== 'ans') throw new Error(`model scan did not fill the form: ${names} -> ${outputs}`)
// Ishigami's inputs are uniform on [-pi, pi]
for (const v of ['x1', 'x2', 'x3']) {
  await page.getByLabel(`Input ${['x1', 'x2', 'x3'].indexOf(v) + 1} name`).locator('xpath=..').getByLabel('Lower bound').fill('-3.14159')
  await page.getByLabel(`Input ${['x1', 'x2', 'x3'].indexOf(v) + 1} name`).locator('xpath=..').getByLabel('Upper bound').fill('3.14159')
}
await page.getByRole('radio', { name: 'Latin hypercube (stratified)' }).click()
await page.getByLabel('Samples').fill('50')
await page.screenshot({ path: `${out}/w03-form-${theme}.png` })

// a wrong answer is marked on its field
await page.getByLabel('Samples').fill('1')
await page.getByRole('button', { name: 'Create workflow' }).click()
await page.waitForSelector('text=must be at least 2')
await page.screenshot({ path: `${out}/w04-error-${theme}.png` })
await page.getByLabel('Samples').fill('50')

// create: the deck opens on the canvas with its entities
await page.getByRole('button', { name: 'Create workflow' }).click()
await page.waitForSelector('role=dialog[name="Start from a workflow"]', { state: 'detached' })
await page.waitForTimeout(1500)
const nodes = await page.locator('.react-flow__node').count()
if (nodes < 8) throw new Error(`expected the workflow's entities on the canvas, found ${nodes}`)
await page.getByRole('button', { name: 'uncertaintyPropagation.xml' }).waitFor()
await page.screenshot({ path: `${out}/w05-canvas-${theme}.png` })

// the other workflows open their own forms
await page.getByRole('button', { name: 'uncertaintyPropagation.xml' }).click()
await page.getByRole('menuitem', { name: 'New from a workflow…' }).click()
await page.getByRole('button', { name: /Optimize a model output/ }).click()
await page.waitForTimeout(300)
await page.getByLabel('Deck folder').fill(folder)
await page.waitForTimeout(900)
await page.getByLabel('Model file').fill('ishigami.py')
await page.waitForTimeout(300)
const objective = await page.getByRole('dialog', { name: 'Start from a workflow' }).getByLabel('Objective', { exact: true }).inputValue()
if (objective !== 'ans') throw new Error(`objective not offered from the outputs: ${objective}`)
await page.screenshot({ path: `${out}/w06-optimization-form-${theme}.png` })

await browser.close()
if (errors.length) { console.error('console errors:\n' + errors.join('\n')); process.exit(1) }
console.log(`ok: ${nodes} entities on the canvas`)

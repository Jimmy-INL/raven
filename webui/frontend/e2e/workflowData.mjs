// Drive the data workflows in a real browser: point the gallery at a folder with a CSV, pick it, check the
// columns fill the inputs and outputs, create the deck and check it lands on the canvas. Also opens the
// clustering, genetic-algorithm and Bayesian forms. Screenshots to OUT.
// Usage: [PW_CHANNEL=chrome] node e2e/workflowData.mjs http://127.0.0.1:8776 OUT FOLDER [theme]   (FOLDER holds runs.csv: x1,x2,y)
import { chromium } from 'playwright'
const [url, out, folder, theme = 'light'] = process.argv.slice(2)
// PW_CHANNEL=chrome uses the installed Google Chrome instead of Playwright's own browser
const browser = await chromium.launch({ channel: process.env.PW_CHANNEL || undefined })
const page = await browser.newPage({ viewport: { width: 1512, height: 920 }, deviceScaleFactor: 2, colorScheme: theme })
const errors = []
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
page.on('pageerror', e => errors.push(String(e)))
await page.addInitScript(t => localStorage.setItem('studio.theme', t), theme)
await page.goto(url)
await page.waitForSelector('text=Add to deck')
await page.getByRole('button', { name: 'Start from a workflow' }).click()
const dialog = page.getByRole('dialog', { name: 'Start from a workflow' })
await dialog.waitFor()
await page.waitForTimeout(500)
await page.screenshot({ path: `${out}/d01-gallery-${theme}.png` })

// the data surrogate: the CSV's columns fill the inputs and outputs (the last column is the output)
await dialog.getByRole('button', { name: /Train a surrogate from data/ }).click()
await dialog.getByLabel('Deck folder').fill(folder)
await page.waitForTimeout(900)
await dialog.getByLabel('Data file').fill('runs.csv')
await page.waitForTimeout(300)
const inputs = await dialog.getByLabel('Inputs', { exact: true }).inputValue()
const outputs = await dialog.getByLabel('Outputs', { exact: true }).inputValue()
if (inputs !== 'x1, x2' || outputs !== 'y') throw new Error(`the CSV did not fill the form: ${inputs} -> ${outputs}`)
await dialog.getByText(/^Columns x1, x2, y/).waitFor()
await page.screenshot({ path: `${out}/d02-data-form-${theme}.png` })
await dialog.getByRole('button', { name: 'Create workflow' }).click()
await dialog.waitFor({ state: 'detached' })
await page.waitForTimeout(1500)
const nodes = await page.locator('.react-flow__node').count()
if (nodes < 6) throw new Error(`expected the workflow's entities on the canvas, found ${nodes}`)
await page.getByRole('button', { name: 'surrogateFromData.xml' }).waitFor()
await page.screenshot({ path: `${out}/d03-data-canvas-${theme}.png` })

// the other new forms open
for (const [card, shot] of [[/Cluster a dataset/, 'd04-clustering'], [/genetic algorithm/, 'd05-ga'], [/Bayesian/, 'd06-bayesian']]) {
  await page.getByRole('button', { name: 'surrogateFromData.xml' }).click()
  await page.getByRole('menuitem', { name: 'New from a workflow…' }).click()
  await dialog.waitFor()
  await dialog.getByRole('button', { name: card }).click()
  await page.waitForTimeout(400)
  await page.screenshot({ path: `${out}/${shot}-form-${theme}.png` })
  await page.keyboard.press('Escape')
  await dialog.waitFor({ state: 'detached' })
}

await browser.close()
if (errors.length) { console.error('console errors:\n' + errors.join('\n')); process.exit(1) }
console.log(`ok: ${nodes} entities on the canvas`)

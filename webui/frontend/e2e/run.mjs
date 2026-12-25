// Open an optimization example in dark mode, screenshot, then run the MonteCarlo tutorial deck with
// RAVEN from the GUI and screenshot the run console. A clean finish opens the Results view on the run's
// folder (screenshot), and "Back to the log" returns to the console. Usage: node e2e/run.mjs URL OUT
import { chromium } from 'playwright'
const [url, out] = process.argv.slice(2)
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1512, height: 920 }, deviceScaleFactor: 2, colorScheme: 'dark' })
const errors = []
page.on('pageerror', e => { errors.push(String(e)); console.log('PAGEERROR', String(e.stack ?? e).split('\n').slice(0, 8).join('\n')) })
page.on('console', m => { if (m.type() === 'error') errors.push(m.text()) })
await page.addInitScript(() => localStorage.setItem('studio.theme', 'dark'))
await page.goto(url)
await page.waitForSelector('text=Add to deck')
const openExample = async title => {
  await page.locator('header button.font-code').first().click()
  await page.getByRole('menuitem', { name: 'Open a guide example' }).click()
  await page.getByRole('button', { name: new RegExp('^' + title, 'i') }).first().click()
  await page.waitForTimeout(1800)
}
await openExample('Constrain')
await page.screenshot({ path: `${out}/20-optim-dark.png` })
await page.locator('.react-flow__node').filter({ has: page.getByText('opter', { exact: true }) }).first().click().catch(() => {})
await page.waitForTimeout(500)
await page.screenshot({ path: `${out}/21-optim-selected-dark.png` })
await openExample('Monte carlo')
await page.screenshot({ path: `${out}/22-tutorial-dark.png` })
await page.locator('[data-action="run"]').click()
let inResults = false
for (let i = 0; i < 90; i++) {
  await page.waitForTimeout(1000)
  if (await page.locator('[data-view="results"]').count()) { inResults = true; break }
  const txt = await page.locator('main').innerText()
  if (/Finished|Failed|Stopped/.test(txt.split('\n').slice(0, 40).join('\n'))) break
  if (i === 3) await page.screenshot({ path: `${out}/23-running-dark.png` })
}
if (inResults) {
  await page.waitForTimeout(1500)
  await page.screenshot({ path: `${out}/24-run-results-dark.png` })
  await page.getByRole('button', { name: 'Back to the log' }).click()
  await page.waitForTimeout(400)
}
await page.screenshot({ path: `${out}/24-run-done-dark.png` })
console.log(JSON.stringify({ inResults, errors: errors.slice(0, 10) }))
await browser.close()

// Guided demo: build a Monte Carlo sampling + plot case from an empty deck, on the canvas only.
// Opens a visible browser with captions and a visible cursor, then leaves it open to explore.
//   node e2e/demo-sampling-plot.mjs [url] [--headless] [--fast]
import { chromium } from 'playwright'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const args = process.argv.slice(2)
const url = args.find(a => a.startsWith('http')) ?? 'http://127.0.0.1:8765'
const headless = args.includes('--headless')
const fast = args.includes('--fast')
const T = ms => (fast ? Math.min(ms, 120) : ms)
const MODEL = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../tests/framework/AnalyticModels/projectile.py')

// RECORD=<dir>: record the browser to video (fixed 1680x980 viewport so the video is crisp)
const record = process.env.RECORD
const VIEW = { width: 1680, height: 980 }
const browser = await chromium.launch({ headless, args: ['--window-size=1700,1100'] })
const context = await browser.newContext({
  viewport: headless || record ? VIEW : null,
  ...(record ? { recordVideo: { dir: record, size: VIEW } } : {}),
})
const page = await context.newPage()
page.on('pageerror', e => console.log('PAGEERROR', String(e)))
await page.addInitScript(() => {
  localStorage.setItem('studio.theme', 'light')
  localStorage.setItem('studio.detail', 'full')
  addEventListener('DOMContentLoaded', () => {
    const dot = document.createElement('div')
    dot.style.cssText = 'position:fixed;z-index:2147483647;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;border:2px solid #1766E8;background:rgba(23,102,232,.18);pointer-events:none;transition:transform .12s'
    document.body.appendChild(dot)
    addEventListener('pointermove', e => { dot.style.left = e.clientX + 'px'; dot.style.top = e.clientY + 'px' }, true)
    addEventListener('pointerdown', () => { dot.style.transform = 'scale(.7)' }, true)
    addEventListener('pointerup', () => { dot.style.transform = 'scale(1)' }, true)
    const cap = document.createElement('div')
    cap.id = 'demo-caption'
    cap.style.cssText = 'position:fixed;z-index:2147483646;left:50%;top:64px;transform:translateX(-50%);max-width:760px;padding:12px 18px;border-radius:12px;background:#0E1A26;color:#fff;font:500 15px/1.45 "Archivo Variable",system-ui;box-shadow:0 18px 40px -8px rgba(14,26,38,.4);pointer-events:none;opacity:0;transition:opacity .25s'
    document.body.appendChild(cap)
  })
})

const say = async (step, text, ms = 2600) => {
  await page.evaluate(([s, t]) => {
    const c = document.getElementById('demo-caption')
    c.innerHTML = (s ? `<span style="opacity:.6;margin-right:10px">${s}</span>` : '') + t
    c.style.opacity = '1'
  }, [step, text])
  await page.waitForTimeout(T(ms))
}
const pause = ms => page.waitForTimeout(T(ms))
const center = async loc => { const b = await loc.boundingBox(); return { x: b.x + b.width / 2, y: b.y + b.height / 2 } }
const glide = async (to, steps = 30) => { await page.mouse.move(to.x, to.y, { steps: fast ? 6 : steps }) }
const drag = async (from, to, steps = 45, tag = '') => {
  await glide(from, 20); await pause(250)
  await page.mouse.down(); await pause(120)
  await page.mouse.move(from.x + 8, from.y + 4, { steps: 3 })
  await page.mouse.move(to.x, to.y, { steps: fast ? 8 : steps }); await pause(500)
  if (process.env.DEBUG && tag) {
    const edges = await page.locator('.react-flow__edge').count()
    const label = await page.locator('foreignObject .chip').innerText({ timeout: 500 }).catch(() => '(no snap label)')
    console.log('DEBUG', tag, 'from', JSON.stringify(from), 'to', JSON.stringify(to), 'edges', edges, 'snap:', label)
    await page.screenshot({ path: `/Users/abdomg/raven_studio_work/shots/debug-${tag}.png` })
  }
  await page.mouse.up(); await pause(700)
}
const pane = async () => page.locator('[data-canvas]').boundingBox()
const at = async (fx, fy) => { const p = await pane(); return { x: p.x + p.width * fx, y: p.y + p.height * fy } }
const node = name => page.locator(`.react-flow__node:has(span[title="${name}"])`)
const handle = (name, id) => node(name).locator(`.react-flow__handle[data-handleid="${id}"]`)
const insp = page.locator('aside[aria-label="Inspector"]')
const search = page.getByLabel('Search entity types')

async function fromPalette(query, label, target) {
  await search.fill(query); await pause(400)
  const card = page.getByRole('button', { name: label, exact: true })
  await drag(await center(card), target)
  await search.fill('')
}
async function rename(name) {
  const box = insp.getByLabel('Entity name')
  await box.click(); await box.fill(name); await pause(300); await box.press('Enter'); await pause(500)
}
async function addOptional(child, scope = insp) {
  const toggle = scope.getByRole('button', { name: /optional sub-node/ }).last()
  if (!(await scope.getByRole('button', { name: child, exact: true }).count())) { await toggle.click(); await pause(300) }
  await scope.getByRole('button', { name: child, exact: true }).first().click(); await pause(400)
}
async function type(label, value) {
  const f = insp.getByLabel(label, { exact: true }).last()
  await f.click(); await f.fill(value); await pause(450)
}
async function attr(name, value) {
  const f = insp.locator(`label:has(span:text-is("${name}"))`).locator('input, select').first()
  if ((await f.evaluate(e => e.tagName)) === 'SELECT') await f.selectOption(value)
  else { await f.click(); await f.fill(value) }
  await pause(450)
}

// ------------------------------------------------------------------------------------------------
await page.goto(url)
await page.waitForSelector('text=Add to deck')
await page.waitForFunction(() => document.querySelectorAll('aside[aria-label="Entity palette"] li').length > 10)
await say('', 'RAVEN Studio: we will build a Monte Carlo study of a projectile and plot the samples, using only the canvas.', 4200)
await page.getByLabel('Zoom out').click(); await pause(200)

await say('1 / 8', 'Drag a Normal distribution from the palette onto the canvas. It is the uncertainty of the launch speed v0.')
await fromPalette('Normal', 'Add Normal (Distributions)', await at(0.17, 0.30))
await rename('v0_dist')
await addOptional('mean'); await type('mean', '30')
await addOptional('sigma'); await type('sigma', '5')

await say('', 'A Uniform distribution for the launch angle, between 5 and 85 degrees.')
await fromPalette('Uniform', 'Add Uniform (Distributions)', await at(0.17, 0.52))
await rename('angle_dist')
await addOptional('lowerBound'); await type('lowerBound', '5')
await addOptional('upperBound'); await type('upperBound', '85')

await say('2 / 8', 'Now the sampler. Drop a MonteCarlo sampler next to them and ask for 100 samples.')
await fromPalette('MonteCarlo', 'Add MonteCarlo (Samplers)', await at(0.40, 0.40))
await rename('mc')
await addOptional('samplerInit')
const init = insp.locator('div.rounded-m.border').filter({ has: page.locator('span.font-code', { hasText: /^samplerInit$/ }) }).first()
await addOptional('limit', init); await type('limit', '100')

await say('3 / 8', 'Wire each distribution into the sampler: drag from its socket on the right to the sampler\'s distributions port. The wire snaps on and shows what it will write.', 3400)
await drag(await center(handle('v0_dist', 'out')), await center(handle('mc', 'port:distribution')), 60, 'v0')
await drag(await center(handle('angle_dist', 'out')), await center(handle('mc', 'port:distribution')), 60, 'angle')
await say('', 'Each wire became a &lt;variable&gt; in the sampler, named after the distribution: v0 and angle.', 3000)

await say('4 / 8', 'The model RAVEN runs: an ExternalModel that loads projectile.py from RAVEN\'s test models.')
await fromPalette('ExternalModel', 'Add ExternalModel (Models)', await at(0.40, 0.72))
await rename('projectile')
await attr('ModuleToLoad', MODEL)
await addOptional('variables'); await type('variables', 'x,y,v0,angle,r,t,timeOption')

await say('5 / 8', 'A PointSet holds the results: inputs v0, angle and outputs r (range) and t (flight time).')
await fromPalette('PointSet', 'Add PointSet (DataObjects)', await at(0.80, 0.36))
await rename('samples')
await type('Input', 'v0,angle')
await type('Output', 'r,t')
await say('', 'RAVEN does not let a MultiRun read and write the same data object, so the step gets its own input: a placeholder PointSet with the same input variables.', 3400)
await fromPalette('PointSet', 'Add PointSet (DataObjects)', await at(0.40, 0.92))
await rename('placeholder')
await type('Input', 'v0,angle')
await type('Output', 'OutputPlaceHolder')

await say('6 / 8', 'A MultiRun step runs the model at every sample. Drop it in the middle; its ports show what it still needs (orange = required).', 3200)
await fromPalette('MultiRun', 'Add MultiRun (Steps)', await at(0.62, 0.58))
await rename('sample')
await say('', 'Wire the step: Model, Sampler and the placeholder Input on the left; Output on the right goes into samples.', 2600)
await drag(await center(handle('sample', 'port:Model')), await center(handle('projectile', 'out')), 45, 'model')
await drag(await center(handle('sample', 'port:Sampler')), await center(handle('mc', 'out')), 45, 'sampler')
await drag(await center(handle('sample', 'port:Input')), await center(handle('placeholder', 'out')), 45, 'input')
await drag(await center(handle('sample', 'port:Output')), await center(node('samples')), 45, 'out-samples')

await say('7 / 8', 'The plot. Drop a Plot straight onto the PointSet: it arrives already wired, with source = samples.', 3200)
await fromPalette('Plot', 'Add Plot (OutStreams)', await center(node('samples')))
await rename('samplesPlot')
await attr('subType', 'SamplePlot'); await pause(600)
await addOptional('vars'); await type('vars', 'v0,angle,r')
await say('', 'Route the plot into the step\'s Output too, so RAVEN draws it when the step finishes.', 2400)
await drag(await center(handle('sample', 'port:Output')), await center(node('samplesPlot')), 45, 'out-plot')

await say('8 / 8', 'Tidy lays the deck out left to right, the way data flows. Then Validate checks it with RAVEN\'s own input specs.', 3000)
await page.getByRole('button', { name: 'Tidy' }).click(); await pause(1400)
await page.getByLabel('Zoom in').click(); await pause(500)
await page.keyboard.press('Escape')
await page.getByRole('button', { name: /^Validate/ }).click()
const vbtn = page.locator('header button[title^="Check the deck"]')
await page.waitForFunction(el => /^\s*(Valid|\d+ errors?)\s*$/.test(el.innerText), await vbtn.elementHandle(), { timeout: 60000 })
const verdict = (await vbtn.innerText()).trim()
await say('', `RAVEN's validator says: ${verdict}. Here is the XML the canvas wrote.`, 2600)
await page.getByRole('button', { name: 'XML', exact: true }).click(); await pause(5000)
await page.getByRole('button', { name: 'Canvas', exact: true }).click(); await pause(800)
if (!process.env.NO_RUN) {
  await say('', 'Now run it. Run sends the deck to RAVEN; the log streams in and the running step lights up.', 3000)
  await page.locator('[data-action="run"]').click()
  const main = page.locator('main')
  const outcome = async () => {
    for (let i = 0; i < 300; i++) {
      await page.waitForTimeout(1000)
      const text = await main.innerText()
      if (/RAVEN did not start/.test(text)) return 'library'
      if (/Finished/.test(text)) return 'done'
      if (/Failed|Stopped/.test(text) && !/RAVEN did not start/.test(text) && i > 3) return 'failed'
    }
    return 'timeout'
  }
  let result = await outcome()
  if (result === 'library') {
    await say('', 'RAVEN stopped at its library check: this Python environment is older than this RAVEN pins. The card lists each library.', 4200)
    await glide(await center(page.getByRole('button', { name: 'Run anyway (skip version check)' })), 25); await pause(600)
    await say('', 'Run anyway skips only that check (RAVEN_IGNORE_VERSIONS=1). Fine for trying a deck; update the environment for real results.', 3800)
    await page.getByRole('button', { name: 'Run anyway (skip version check)' }).click()
    result = await outcome()
  }
  if (result === 'done') {
    await say('', 'RAVEN finished: 100 samples through the projectile model, and the plot was written. Back to the canvas.', 3200)
  } else {
    await say('', `The run ended with: ${result}. The log above shows why.`, 4000)
  }
  console.log('RUN_RESULT', result)
  await page.getByRole('button', { name: 'Canvas', exact: true }).click(); await pause(1000)
}
await say('', 'Done. The window stays open: drag nodes, draw or cut wires, try Essentials or Guided in the detail menu. Close the window when finished.', 6000)
await page.evaluate(() => { document.getElementById('demo-caption').style.opacity = '0' })
console.log('DEMO_DONE', verdict)
if (headless) {
  await page.screenshot({ path: process.env.SHOT ?? 'demo-final.png' })
  if (process.env.SAVE_XML) {
    await page.getByRole('button', { name: 'XML', exact: true }).click(); await pause(1500)
    const xml = await page.locator('.cm-content').evaluate(el => el.cmView?.view?.state.doc.toString() ?? [...el.querySelectorAll('.cm-line')].map(l => l.textContent).join('\n'))
    const { writeFileSync } = await import('node:fs')
    writeFileSync(process.env.SAVE_XML, xml + '\n')
  }
  await context.close(); await browser.close()
} else if (record) {
  await context.close(); await browser.close()   // finish the video file
} else {
  await page.waitForEvent('close', { timeout: 0 }).catch(() => {})
  await browser.close().catch(() => {})
}
if (record) console.log('VIDEO', await page.video()?.path())

// Export the same CSVs a reader downloads, without contacting other sites.
import { chromium } from 'playwright'
import { writeFile } from 'node:fs/promises'
import assert from 'node:assert/strict'

const browser = await chromium.launch({chromiumSandbox:true})
try {
  const context = await browser.newContext({offline:true})
  try {
    const page = await context.newPage()
    const errors = []
    page.on('pageerror', e => errors.push(e.message))
    await page.goto(new URL('../blog/index.html', import.meta.url).href)
    const tables = await page.locator('a.csv').evaluateAll(links =>
      Promise.all(links.map(async link => [link.download, await (await fetch(link.href)).text()])))
    assert.deepEqual(errors, [])
    assert.deepEqual(tables.map(([name])=>name).sort(),
      ['category-hits.csv','layer-category-hits.csv','layer-validation.csv','paired-fold-outcomes.csv'])
    for (const [name,text] of tables) {
      await writeFile(new URL('../research/tables/'+name,import.meta.url), text)
      console.log(name, text.trim().split('\n').length-1, 'rows')
    }
  } finally { await context.close() }
} finally { await browser.close() }

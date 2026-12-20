import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { chromium } from 'playwright'

const kit = process.argv[2]
const browser = await chromium.launch({ chromiumSandbox: true })
try {
  for (const width of [1280, 390]) {
    const context = await browser.newContext({viewport:{width,height:840}, reducedMotion:'reduce'})
    try {
      const errors = []
      const page = await context.newPage()
      page.setDefaultTimeout(5000)
      page.on('pageerror', err => errors.push(err.message))
      await page.route('**/*', async route => {
        const {origin, protocol, pathname} = new URL(route.request().url())
        if (protocol === 'file:') return route.continue()
        if (origin !== 'http://kit.test') return route.abort()
        if (pathname === '/swap/values.json') return route.fulfill({status:404,body:''})
        const path = join(kit,pathname)
        return route.fulfill({path})
      })
      await page.goto(pathToFileURL(join(kit,'blog/index.html')).href)
      assert.equal(await page.locator('img').count(), 2)
      assert.ok(await page.evaluate(()=>Array.from(document.images).every(i=>i.naturalWidth>0)))
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
      assert.deepEqual(await page.locator('a[href^="#"]').evaluateAll(links =>
        links.map(a => a.hash).filter(hash => !document.getElementById(hash.slice(1)))), [])
      for (const [id, answer] of [['showPartial','Berlin'],['showFull','Paris'],['showReverse','Paris']]) {
        await page.locator('#'+id).click()
        assert.equal(await page.locator('#answer').textContent(), answer)
      }
      for (const plate of await page.locator('#portraits .plate').all()) {
        await plate.click()
        assert.ok(await page.locator('#explorer img').isVisible())
        await page.locator('#closeExplorer').click()
      }
      for (const [label, score] of [['Strict', '30.3%'], ['First line', '34.1%']]) {
        await page.locator('#score').getByRole('button', {name:label}).click()
        assert.ok((await page.locator('#overview').innerText()).includes(score))
      }
      for (const group of ['route','pairRoute']) {
        for (const b of await page.locator('#'+group+' button').all()) {
          await b.click()
          assert.equal(await b.getAttribute('aria-pressed'),'true')
        }
      }
      const csv = await page.locator('a.csv').evaluateAll(links =>
        Promise.all(links.map(async a=>[a.download,await (await fetch(a.href)).text()])))
      assert.equal(csv.length,4)
      for (const [name,text] of csv)
        assert.equal(text,await readFile(join(kit,'research/tables',name),'utf8'))
      for (const reverse of [false,true]) {
        await page.goto('http://kit.test/swap/index.html'+(reverse?'?donor=inkling':''))
        await page.locator('#missing').waitFor({state:'visible'})
        assert.ok(await page.locator('#zoom').isHidden())
        assert.equal(await page.locator('#questions section').first().getAttribute('data-role'),
          reverse?'recipient':'donor')
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
        for (const b of await page.locator('nav button').all()) {
          await b.click()
          assert.equal(await b.getAttribute('aria-pressed'),'true')
        }
        assert.ok(await page.locator('#answers [data-role=recipient] span').isVisible())
        if (!reverse) {
          await page.locator('#reset input').uncheck()
          assert.ok((await page.locator('#answers [data-role=recipient]').innerText()).endsWith('Berlin'))
        }
        await page.locator('#guide').click()
        assert.equal(await page.locator('#questions section').first().getAttribute('data-role'),
          reverse?'donor':'recipient')
      }
      assert.deepEqual(errors,[])
      console.log(width, 'px · offline article, figures, CSVs, both swap directions and reset verified')
    } finally { await context.close() }
  }
} finally { await browser.close() }

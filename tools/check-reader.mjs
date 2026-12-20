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
        const path = join(kit,pathname.endsWith('/') ? pathname+'index.html' : pathname)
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
      await page.goto('http://kit.test/blog/')
      const explore = page.locator('#exploreMath')
      const values = JSON.parse(await readFile(join(kit,'swap/examples/france-germany.json'),'utf8'))
      for (const reverse of [false,true]) {
        await page.locator('#route button').nth(Number(reverse)).click()
        assert.equal(await explore.evaluate(a => a.href),
          'http://kit.test/swap/'+(reverse?'?donor=inkling':''))
        await explore.click()
        const run = values[Number(reverse)]
        await page.waitForFunction(() => document.querySelector('#inputChannel')?.value)
        await page.getByText('24×',{exact:true}).waitFor()
        assert.ok(await page.locator('#missing').isHidden())
        assert.ok(await page.locator('#zoom').isVisible())
        const input = page.locator('#inputChannel')
        const output = page.locator('#outputChannel')
        assert.equal(await input.inputValue(), String(run.strongest[0]))
        for (const row of [run.after.length - 1, 0]) {
          await output.fill(String(row))
          await input.fill('100')
          assert.ok((await page.locator('#live').textContent()).includes('Input 100 = '+run.input[100]))
          assert.ok((await page.locator('#live').textContent()).includes('written '+run.after[row]))
          await page.locator('#largest').click()
          assert.equal(await input.inputValue(), String(run.strongest[row]))
        }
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
        assert.equal(await input.inputValue(), String(values[Number(!reverse)].strongest[0]))
        await page.locator('.brand a').click()
        await page.waitForURL('http://kit.test/blog/index.html#swap')
      }
      // A missing private capture must never silently show the bundled example.
      await page.goto('http://kit.test/swap/?data=local')
      await page.locator('#missing').waitFor({state:'visible'})
      assert.ok(await page.locator('#zoom').isHidden())
      assert.deepEqual(errors,[])
      console.log(width, 'px · offline article, figures, CSVs, both swap directions and reset verified')
    } finally { await context.close() }
  }
} finally { await browser.close() }

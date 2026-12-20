import { draw } from './scene.js'
import { camera, focusZoom, layerZoom } from './camera.js'
import { channels } from './layers.js'

const $ = (id) => document.getElementById(id)
const buttons = [...document.querySelectorAll('nav button')]
const questions = [...$('questions').children]
const answers = [...$('answers').children]
const reset = $('reset').querySelector('input')

const diagram = $('diagram')

// Direct questions and first-line sentence completions use separate maps.
const routes = [
  {
    reverse: false,
    sites: [6, 6],
    input: '2,048',
    output: '2,304',
    rank: 718,
    scale: '15.927',
    read: 'Qwen4 blends its four streams at layer 6.',
    write:
      'At step 6, the same 2,304 BF16 values overwrite the residual and embedding, channel by channel',
    hits: [376, 280, 15, 537],
  },
  {
    reverse: true,
    sites: [11, 12],
    input: '2,304',
    output: '8,192',
    rank: 722,
    scale: '0.512',
    read: 'At step 12, Inkling blends the embedding, saved step 6 residual and previous layer output from L12. The fitted map takes the captured attention input.',
    write:
      'Before layer 11, four consecutive blocks of 2,048 BF16 values overwrite Qwen4’s four residual streams.',
    hits: [292, 149, 16, 528],
  },
]
const rate = (hits) => ((hits / 1103) * 100).toFixed(1) + '%'
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const stops = [0.92, 1.5, 3]
const entry = new URLSearchParams(location.search)
reset.checked = entry.get('reset') !== '0'
let route = routes[entry.get('donor') === 'inkling' ? 1 : 0]
let position = entry.get('view') === 'original' ? stops[0] : stops[2]
let playing = false
let frame,
  last,
  pulse,
  phase = -1
const values = channels(
  diagram,
  () => {
    play(false)
    render()
  },
  () => describe(stageAt(position), cueAt(position)),
)
const zoom = camera($('scene'), () => {
  play(false)
  $('note').hidden = true
  if (zoom.level === 1) describe(stageAt(position), cueAt(position))
  render()
})

function showRoute() {
  const { reverse, input, output, rank, scale } = route
  questions.forEach((section, i) => {
    const donor = i === Number(reverse)
    answers[i].dataset.role = section.dataset.role = donor ? 'donor' : 'recipient'
    section.querySelector('small').textContent = donor ? 'Donor' : 'Recipient'
    section.querySelector('mark').textContent = donor ? 'France' : 'Germany'
  })
  questions[0].querySelector('div').textContent =
    'Layer ' +
    route.sites[0] +
    ' (L' +
    String(route.sites[0] + 1).padStart(2, '0') +
    ') · 4 streams'
  questions[1].querySelector('div').textContent =
    'Step ' + route.sites[1] + ' (L' + String(route.sites[1] + 1).padStart(2, '0') + ') · pass 1'
  $('mapFacts').textContent =
    'For these questions, the fitted matrix has ' +
    output +
    ' rows and ' +
    input +
    ' columns, rank ' +
    rank +
    ' and a scale of ' +
    scale +
    '.'
}

function describe(stage, cue) {
  const { reverse, read, write, rank, scale } = route
  const target = reverse ? 'Qwen4' : 'Inkling'
  const skipped = !reverse && !reset.checked
  const result = skipped ? 'Berlin' : 'Paris'
  $('note').hidden = true
  $('partial').hidden = !skipped
  const instructions = [
    [
      'No swap',
      'Separate runs',
      'First, test both models on their own.',
      'Both models knew 1,210 of 13,065 PopQA facts. Here the donor reads about France and the recipient about Germany.',
    ],
    [
      'Center, project and scale',
      'Rank ' + rank + ' · Scale ' + scale,
      'Map the attention input for France.',
      'Each row gives a weighted sum of centered inputs. The map scales that sum and adds the recipient’s mean. The map was fit on 724 other facts.',
    ],
    [
      reverse ? 'Residual replaced' : 'One vector → two writes',
      reverse ? '4 streams × 2,048' : 'Overwrite Residual and Embedding',
      target + ' still reads Germany and answers ' + result + '.',
      reverse
        ? write + ' The prompt and weights stay fixed.'
        : write +
          (skipped
            ? '. Inkling reloads the original reset copies at steps 18 and 30.'
            : '. The same vector also replaces both reset copies. Inkling reloads them at steps 18 and 30.'),
    ],
  ]
  let [operation, detail, title, note] = instructions[stage]
  if (cue === 'prefill') operation = 'Reading prompts'
  if (cue === 'read') operation = 'Read France'
  if (cue === 'write')
    operation = reverse ? 'Write to Germany’s residual' : 'Copy to Residual and Embedding'
  if (cue === 'resume') {
    title = target + ' continues with the original prompt.'
    operation = 'Predicting the answer'
  }
  $('experiment').dataset.stage = stage
  $('operation').textContent = operation
  $('detail').textContent = detail
  $('reset').hidden = reverse || stage === 0

  diagram.setAttribute(
    'aria-label',
    'Qwen4 on the left and Inkling on the right. ' +
      (stage ? read + ' ' + route.input + ' values become ' + route.output + '. ' : '') +
      title +
      ' ' +
      note,
  )

  buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === stage)))

  answers.forEach((el, i) => {
    const donor = i === Number(reverse)
    let label = 'Original answer',
      value = '<strong>' + (donor ? 'Paris' : 'Berlin') + '</strong>'
    if (cue === 'prefill') value = '…'
    if (!donor && stage === 2) {
      label = 'Before → After'
      value =
        '<strong>Berlin</strong> <i>→</i> ' +
        (cue === 'resume' ? '…' : skipped ? '<strong>Berlin</strong>' : '<span>Paris</span>')
    }
    el.innerHTML = '<small>' + label + '</small>' + value
  })
}

const stageAt = (t) => Math.min(Math.floor(t), 2)
const cueAt = (t) => {
  if (t < 0.8) return 'prefill'
  if (t < 1) return 'baseline'
  if (t < 1.35) return 'read'
  if (t < 1.72) return 'map'
  if (t < 2) return 'write'
  if (t < 2.75) return 'resume'
  return 'answer'
}

function render() {
  const time = reduced.matches ? stops[stageAt(position)] : position
  const sample = values.update(route, time >= 1.8 ? 2 : stageAt(time), reset.checked)
  if (sample) sample.phase = playing ? (time - 1.05) / 0.91 : phase
  draw(diagram, route, time, reset.checked, zoom, sample, values.hits)
}

function seek(t, force = false) {
  const stage = stageAt(t)
  if (force || cueAt(t) !== cueAt(position)) describe(stage, cueAt(t))
  position = t

  render()
}

function pulseMap() {
  if (reduced.matches || zoom.level < 3) return
  const start = performance.now()
  function step(now) {
    phase = Math.max(0, (now - start) / 4100)
    if (phase >= 1) phase = -1
    else pulse = requestAnimationFrame(step)
    render()
  }
  pulse = requestAnimationFrame(step)
}
function play(on) {
  cancelAnimationFrame(pulse)
  phase = -1
  cancelAnimationFrame(frame)
  playing = on
  if (!playing) return
  describe(stageAt(position), cueAt(position))
  if (position === 3 || position === stops[0]) seek(0)
  last = performance.now()
  frame = requestAnimationFrame(tick)
}

function tick(now) {
  const t = Math.min(3, position + Math.max(0, now - last) / 4800)
  last = now
  seek(t)
  if (t === 3) play(false)
  else frame = requestAnimationFrame(tick)
}

function jump(i) {
  play(false)
  seek(stops[i], true)
  if (i === 1) pulseMap()
}
buttons.forEach((b, i) => (b.onclick = () => jump(i)))
function syncUrl() {
  const url = new URL(location.href)
  if (route.reverse) url.searchParams.set('donor', 'inkling')
  else url.searchParams.delete('donor')
  if (!route.reverse && !reset.checked) url.searchParams.set('reset', '0')
  else url.searchParams.delete('reset')
  history.replaceState(history.state, '', url)
}
$('guide').onclick = () => {
  play(false)
  route = routes[Number(!route.reverse)]
  syncUrl()
  showRoute()
  seek(position, true)
}
reset.onchange = () => {
  play(false)
  syncUrl()
  seek(3, true)
}
for (const [id, dialog] of [
  ['info', 'about'],
  ['metric', 'results'],
]) {
  $(id).onclick = () => {
    play(false)
    if (id === 'metric') $('about').close()
    $(dialog).showModal()
  }
}
$('rates').innerHTML =
  '<b>Method</b><b>Into Inkling</b><b>Into Qwen4</b>' +
  ['Fitted map', 'Ridge regression', 'Random map', 'Self-swap']
    .map(
      (name, i) =>
        '<div>' +
        name +
        '</div>' +
        routes.map((r) => '<span>' + rate(r.hits[i]) + '</span>').join(''),
    )
    .join('')
document.addEventListener('keydown', (e) => {
  if (
    document.querySelector('dialog[open]') ||
    e.target.matches('input,select') ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey
  )
    return
  if (e.key === 'Escape') {
    $('home').click()
    describe(stageAt(position), cueAt(position))
  } else if (e.key === 'ArrowLeft') jump(Math.max(0, stageAt(position) - 1))
  else if (e.key === 'ArrowRight') jump(Math.min(2, stageAt(position) + 1))
  else if (e.code === 'Space' && !e.target.matches('button')) play(!playing)
  else return
  e.preventDefault()
})
showRoute()
play(false)
seek(position, true)
new ResizeObserver(render).observe(diagram)
document.fonts.ready.then(render)

function locate() {
  zoom.to(location.hash === '#overview' ? 1 : location.hash === '#focus' ? focusZoom : layerZoom)
}
window.addEventListener('hashchange', locate)
locate()

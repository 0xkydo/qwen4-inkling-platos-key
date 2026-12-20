import { drawTower } from './towers.js'
import { focusZoom, layerZoom } from './camera.js'
import { createClock } from './playback.js'
import { drawModels, geometry } from './models.js'
import { drawFlow } from './flow.js?vector-lengths'
import { tensorPainter, weightTile } from './tensors.js'

const clocks = [createClock(40), createClock(48)]
const donor = '#38738b'
const writeColor = (route) => (route.reverse ? donor : '#ad7131')
const clamp = (n) => Math.max(0, Math.min(1, n))

// Lines illustrate alignment. Their count and color don't encode activations.
function bridge(ctx, from, to, route, progress, h, open) {
  const recipient = writeColor(route)
  const gap = Math.abs(to.x - from.x)
  const narrow = gap < 245
  const size = Math.min(gap * 0.21, h * (0.19 - open * 0.07), 84)
  const cy = Math.max((from.y + to.y) / 2, h * (0.31 - open * 0.08))
  const cx = (from.x + to.x) / 2
  const dir = Math.sign(to.x - from.x)
  const ink = '#243d80'
  const { poly, plate, grid } = tensorPainter(ctx)
  const label = (x, y, value, color, font) => {
    ctx.fillStyle = color
    ctx.font = font
    ctx.fillText(value, x, y)
  }
  ctx.save()
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  const font = '600 ' + (narrow ? 10 : 13) + 'px Inter'
  const read = route.reverse ? 'Step 12' : 'Layer 6'
  const write = route.reverse ? 'Layer 11' : 'Step 6'
  const offset = gap * 0.235
  const top = Math.max(8, Math.min(from.y, to.y, cy - size * 0.45) - (narrow ? 14 : 20))
  label(cx - dir * offset, top, (narrow ? '' : 'Read · ') + read, donor, font)
  label(cx + dir * offset, top, (narrow ? '' : 'Write · ') + write, recipient, font)

  // Fan the two vectors across opposite faces of the same linear map.
  const strands = narrow ? 9 : 21
  for (const input of [true, false]) {
    const sign = input ? -dir : dir
    const p = input ? from : to
    const edge = cx + sign * size * 0.39
    const start = p.x - sign * (narrow ? 4 : 8)
    for (let i = 0; i < strands; i++) {
      const t = i / (strands - 1) - 0.5
      const y = cy + t * size + sign * size * 0.05
      ctx.beginPath()
      ctx.moveTo(start, p.y + t * 4)
      ctx.bezierCurveTo(
        start - sign * gap * 0.19,
        p.y + t * 6,
        edge + sign * gap * 0.19,
        y,
        edge,
        y,
      )
      ctx.strokeStyle = (input ? donor : recipient) + 'aa'
      ctx.lineWidth = 0.95
      ctx.stroke()
    }
  }
  const project = (x, y, z) => [cx + x + z * 0.7, cy + y + x * 0.13 - z * 0.48]
  plate(
    project,
    -size * 0.39,
    -size * 0.5,
    size * 0.78,
    size,
    weightTile[0],
    weightTile[1],
    size * 0.09,
  )
  ctx.save()
  ctx.transform(1, 0.13, 0, 1, cx, cy)
  ctx.translate(-size * 0.39, -size * 0.5)
  const n = narrow ? 5 : 11
  grid(n, n, size * 0.78, size, weightTile[2], 0.55)
  ctx.restore()

  ctx.fillStyle = donor
  ctx.beginPath()
  ctx.arc(from.x, from.y, narrow ? 3 : 5, 0, 2 * Math.PI)
  ctx.fill()
  const arrow = narrow ? 6 : 10
  poly(
    [
      [to.x, to.y],
      [to.x - dir * arrow, to.y - arrow * 0.65],
      [to.x - dir * arrow, to.y + arrow * 0.65],
    ],
    recipient,
  )
  if (progress > 0 && progress < 1) {
    const first = progress < 0.5
    const a = first ? from : { x: cx, y: cy },
      b = first ? { x: cx, y: cy } : to
    const t = (progress * 2) % 1
    ctx.beginPath()
    ctx.arc(
      a.x + t * (b.x - a.x),
      a.y + t * t * (3 - 2 * t) * (b.y - a.y),
      narrow ? 4 : 7,
      0,
      Math.PI * 2,
    )
    ctx.fillStyle = donor
    ctx.fill()
    ctx.lineWidth = 2
    ctx.strokeStyle = 'white'
    ctx.stroke()
  }
  ctx.globalAlpha *= 1 - open * 0.25
  const dimY = Math.max(cy + size * 0.59, from.y, to.y) + (narrow ? 12 : 17)
  const valueFont = '500 ' + (narrow ? 11 : 16) + 'px Plex'
  label(cx - dir * offset, dimY, route.input, donor, valueFont)
  label(cx + dir * offset, dimY, route.output, recipient, valueFont)
  label(cx, dimY, dir === 1 ? '→' : '←', ink, valueFont)
  ctx.restore()
}

export function draw(canvas, route, time, reset, view, sample, hits) {
  const { width: w, height: h } = canvas.getBoundingClientRect()
  if (!w || !h) return
  const ratio = Math.min(devicePixelRatio, 2.5)
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio)
    canvas.height = Math.round(h * ratio)
  }
  const ctx = canvas.getContext('2d')
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
  ctx.clearRect(0, 0, w, h)
  const zoom = view.level
  const u = sample ? Math.min(1, Math.log2(zoom) / Math.log2(layerZoom)) : 0
  const fade = (a, b) => {
    const t = clamp((u - a) / (b - a))
    return t * t * (3 - 2 * t)
  }
  const open = fade(0, 0.46)
  const progress = fade(0.36, 1)
  const focus = fade(Math.log2(15) / Math.log2(layerZoom), 1)
  const scene = canvas.parentElement
  const blend = fade(0.39, 0.54)
  scene.style.setProperty('--summary', 1 - blend)
  scene.toggleAttribute('data-open', u > 0.4)
  const controls = document.getElementById('coordinates')
  controls.style.opacity = fade(0.44, 0.63)
  controls.inert = u < 0.5
  // Magnify the selected layers in place. Past their full extent, continue
  // scaling with the pointer as anchor for individual cells.
  const scale = sample ? Math.max(1, zoom / layerZoom) : 1
  const minWidth = Math.min(984, w * 2.67)
  const width = (w + Math.max(0, minWidth - w) * fade(0.06, 0.75)) * scale
  const reserve = (window.innerWidth <= 720 ? 60 : 29) * fade(0.24, 0.4)
  const available = h - reserve
  // Keep the map legible in short windows. The canvas supports vertical dragging.
  const minHeight = 540
  const height = (available + Math.max(0, minHeight - available) * fade(0.06, 0.75)) * scale
  if (view.anchor) {
    for (const [axis, extent, visible] of [
      ['X', width, w],
      ['Y', height, available],
    ]) {
      const extra = extent - visible
      const old = view['extra' + axis],
        key = 'focus' + axis
      // Zoom about the world point under the pointer, including after panning.
      if (extra > 0 && old > 0 && old !== extra) {
        const at = view['pointer' + axis]
        const point = (at * visible + view[key] * old) / (visible + old)
        view[key] = clamp((point * extent - at * visible) / extra)
      }
    }
  }
  document.getElementById('hint').hidden = true
  const dx = view.focusX * (w - width),
    dy = view.focusY * (available - height)
  view.extraX = width - w
  view.extraY = height - available
  ctx.save()
  ctx.beginPath()
  ctx.rect(0, 0, w, available)
  ctx.clip()
  ctx.translate(dx, dy)
  const tower = parseFloat(getComputedStyle(canvas).getPropertyValue('--tower')) / 100
  const span = width * (tower * (1 - open) + 0.313 * open)
  if (blend < 1) {
    ctx.save()
    const anchors = ['qwen', 'inkling'].map((model, i) => {
      const source = i === Number(route.reverse)
      const site = route.sites[i]
      const clock = clocks[i]
      // Both prompts run once. On replay the recipient resumes at the write.
      let visit = -1
      if (time < 0.8) visit = clock.stepClock(time / 0.8, 1).visit
      else if (time >= 1 && time < 1.22) visit = Math.floor(((time - 1) / 0.22) * site)
      else if (!source && time >= 2 && time < 2.75) {
        const start = (site + 1) / clock.stages
        visit = clock.stepClock(start + ((1 - start) * (time - 2)) / 0.75, 1).visit
      }
      return drawTower(ctx, {
        x: i ? width - span : 0,
        y: 0,
        width: span,
        height,
        model,
        open,
        target: geometry(width, height, !i, source, progress),
        opacity: 1 - blend,
        site,
        source,
        side: i ? 'right' : 'left',
        active: time >= 1 ? site : null,
        visit: visit >= 0 && visit < clock.stages - 2 ? visit : null,
        accent: source ? donor : time < 1.8 ? '#9dabbc' : writeColor(route),
        reset: !route.reverse && reset && time >= 1.8,
      })
    })
    if (time >= 1 && blend < 1) {
      ctx.save()
      ctx.globalAlpha = 1 - blend
      const [a, b] = anchors
      bridge(
        ctx,
        route.reverse ? b : a,
        route.reverse ? a : b,
        route,
        clamp((time - 1.22) / 0.58),
        height,
        open,
      )
      ctx.restore()
    }
    ctx.restore()
  }
  if (blend > 0) {
    ctx.save()
    ctx.globalAlpha = blend
    // Finish the transition to the two isolated layers at the camera stop.
    // The later close-up still controls their stretch and the write callouts.
    const detail = fade(0.5, Math.log2(focusZoom) / Math.log2(layerZoom))
    // Allow for the portion clipped by the minimum scene on smaller screens.
    // Keep the routes anchored to scene coordinates when panning past 24×.
    const gutter = 35 + Math.min(64, (Math.max(0, minWidth - w) * 600) / minWidth)
    const ports = drawModels(
      ctx,
      width,
      height,
      route,
      sample,
      progress,
      detail,
      hits,
      focus,
      gutter,
    )
    const extent = 0.67 + 0.33 * progress
    const offset = (1 - extent) / 2
    ctx.translate(0, height * offset)
    ctx.scale(width / 1200, (height * extent) / 690)
    ports.flat().forEach((p) => (p[1] = (p[1] - 690 * offset) / extent))
    drawFlow(ctx, sample, hits, detail, ports, zoom, focus, gutter)
    ctx.restore()
  }
  ctx.restore()
}

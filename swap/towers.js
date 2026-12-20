import { tensorPainter, weightTile, prefillTile, globalTile, ink, gold } from './tensors.js'

const savedTile = [gold, '#804a16', '#ffe3b8']
const memoryTile = ['#95b7c6', '#65879a', '#e0f2fa']
const localTile = ['#586791', '#364168', '#bfcce7']

// Inkling revisits the same physical rows. The read/write sites
// address logical steps, including both later passes through the middle 12.
function physical(step) {
  if (step == null || step < 18) return step
  return step < 42 ? 6 + ((step - 6) % 12) : step - 24
}

export function drawTower(
  ctx,
  {
    x,
    y,
    width,
    height,
    model,
    active,
    visit,
    accent,
    side,
    reset,

    site,
    source,
    open,
    target,
    opacity,
  },
) {
  const { poly, plate, grid } = tensorPainter(ctx)
  const qwen = model === 'qwen'
  const left = side === 'left'
  const rows = qwen ? 40 : 24
  const picked = qwen ? active : physical(active)
  const current = qwen ? visit : physical(visit)
  const pass = visit >= 6 && visit < 42 ? Math.floor((visit - 6) / 12) + 1 : null
  const labels = width >= 246 && height >= 226
  const ticks = width >= 167 && height >= 165
  const margin = (ticks ? (qwen ? 32 : 44) : qwen ? 5 : 17) * (1 - open * 0.65)
  const start = x + (left ? margin : 4)
  const end = x + width - (left ? 4 : margin)
  const top = y + (labels ? 24 - 17 * open : 5)
  const tilt = Math.min(0.075, (height * 0.055) / width) * (1 - open * 0.42)
  const base = (height - (top - y) - (end - start) * tilt - 5) / (qwen ? 40 : 25)
  const stride = base * (1 - open) + target.stride * open
  const depth = Math.min(stride * 0.49, width * 0.02)
  const span = end - start - depth
  const row = (i) => i + 0.5 + (qwen ? 0 : i >= 18 ? 1 : i >= 6 ? 0.5 : 0)
  const focus = row(physical(site))
  const center = (top + focus * base) * (1 - open) + (target.center - (span * tilt) / 2) * open
  const rowY = (i) => center + ((row(i) - focus) * (1 - open) + (i - site) * open) * stride
  const edgeY = (i) => rowY(i) + (left ? 0 : span * tilt)
  const anchor = left ? x + width : x
  const edge = left ? start : end
  const outward = left ? -1 : 1
  const selected = [accent, accent, '#ffffff']
  const small = stride < 5
  const unit = span / 100
  const font = width < 320 ? 10 : 11

  ctx.save()
  ctx.textBaseline = 'middle'
  ctx.textAlign = 'center'
  if (labels) {
    ctx.globalAlpha = Math.max(0, 1 - open * 2.5)
    ctx.font = '500 ' + font + 'px Inter, sans-serif'
    const titles = qwen
      ? [
          [12, 'Experts'],
          [40, 'Attention'],
          [70, '4 streams'],
          [92, 'Memory'],
        ]
      : [
          [13, 'Experts'],
          [43, 'Attention'],
          [65, 'State'],
          [77, 'Saved'],
          [92, 'KV'],
        ]
    for (const [u, label] of titles) {
      if (label === 'Saved' && width < 332) continue
      ctx.fillStyle = label === 'Saved' ? '#85501e' : ink
      ctx.fillText(label, start + u * unit, top - 13 + u * unit * tilt)
    }
  }

  ctx.globalAlpha = opacity
  ctx.beginPath()
  ctx.moveTo(x, top - 3)
  ctx.lineTo(x + width, top - 3 + width * tilt)
  ctx.lineTo(x + width, y + height)
  ctx.lineTo(x, y + height)
  ctx.closePath()
  ctx.clip()
  // Local X follows the face of each row, with depth rising toward the right.
  ctx.save()
  ctx.transform(1, tilt, 0, 1, start, 0)
  const project = (a, b, z) => [a + z, b - z * 0.56]
  const links = qwen ? [59.5, 66.5, 73.5, 80.5] : [65, 77]
  for (const u of links) {
    poly(
      [
        [u * unit, rowY(0)],
        [u * unit, rowY(rows - 1)],
      ],
      null,
      u === 77 ? '#c5965b' : '#84aebc',
      Math.min(1.4, unit),
      false,
    )
  }

  for (let i = 0; i < rows; i++) {
    const cy = rowY(i)
    if (cy < top - stride - span * tilt || cy > y + height + stride) continue
    const hit = i === picked
    const live = i === current
    const full = (i + 1) % (qwen ? 4 : 6) === 0
    const h = stride * (hit ? 0.61 : 0.45)
    const sy = cy - h / 2 + depth * 0.27
    ctx.save()

    if (hit || live) {
      const half = stride * 0.49
      ctx.fillStyle = hit ? accent + '33' : ink
      ctx.fillRect(-2, cy - half, end - start + 4, half * 2)
    } else {
      ctx.fillStyle = '#bdccd9'
      ctx.fillRect(0, cy, span, 0.7)
    }

    function slab(u, w, tile, columns) {
      const a = unit * u
      const size = unit * w
      // Highlight the actual residual carriers only. Q/K/V projections,
      // expert weights and the KV cache are never overwritten.
      const carrier = tile === prefillTile || (tile === savedTile && !source)
      const [fill, outline, mesh] = hit && carrier ? selected : tile
      plate(project, a, sy, size, h, fill, (hit && carrier) || live ? '#ffffff' : outline, depth)
      if (small || size < 6) return
      ctx.save()
      ctx.translate(a, sy)
      grid(Math.min(columns, Math.floor(size / 2.6)), h >= 6 ? 3 : 1, size, h, mesh, 0.45)
      ctx.restore()
    }

    slab(0, qwen ? 19 : 25, weightTile, 24)
    if (qwen) slab(21, 3, weightTile, 3)
    for (let j = 0; j < 3; j++) slab(28 + j * 9, 7, full ? globalTile : localTile, 8)
    if (qwen) {
      for (let j = 0; j < 4; j++) slab(57 + j * 7, 5, prefillTile, 6)
      slab(86, full ? 14 : 10, memoryTile, full ? 12 : 4)
    } else {
      slab(59, 12, prefillTile, 9)
      if (i % 6 === 0) slab(74, 6, savedTile, 5)
      slab(84, 16, memoryTile, 12)
    }
    ctx.restore()
  }
  ctx.restore()

  if (picked != null) {
    ctx.globalAlpha = 1 - open
    // Carry the guide across untouched memory, attention and expert tiles
    // to the selected residual, not the nearest edge of the stack.
    const px = start + unit * (qwen ? 83 : 59)
    const py = rowY(picked) + (px - start) * tilt
    const lead = [
      [anchor, rowY(picked) + (left ? span * tilt : 0)],
      [px, py],
    ]
    poly(lead, null, 'white', 3.8, false)
    poly(lead, null, accent, 1.7, false)
    ctx.beginPath()
    ctx.arc(px, py, Math.min(4, stride * 0.35), 0, 2 * Math.PI)
    ctx.fillStyle = accent
    ctx.fill()
  }
  ctx.globalAlpha = 1 - open
  // The outer gutter stays clear of the handoff between the two models.
  const gutter = edge + outward * 8
  if (!qwen) {
    const a = edgeY(6)
    const b = edgeY(17)
    const saved = reset ? accent : gold
    const radius = Math.min(3.5, stride * 0.33)
    poly(
      [
        [edge, a],
        [gutter, a],
        [gutter, b],
        [edge, b],
      ],
      null,
      saved,
      1.5,
      false,
    )
    ctx.fillStyle = saved
    ctx.beginPath()
    ctx.arc(gutter, a, radius, 0, Math.PI * 2)
    ctx.fill()
    if (b - a > 61) {
      ctx.save()
      ctx.translate(gutter + outward * (ticks ? 25 : 3), (a + b) / 2)
      ctx.rotate((outward * Math.PI) / 2)
      ctx.font = '600 ' + (ticks ? 11 : 10) + 'px Inter, sans-serif'
      if (!ticks) {
        ctx.fillStyle = '#fff'
        ctx.fillRect(-28, -6, 56, 12)
      }
      ctx.fillStyle = reset ? accent : '#85501e'
      ctx.fillText(pass ? 'Pass ' + pass + '/3' : '3 passes', 0, 0)
      ctx.restore()
    }
  }
  if (ticks) {
    const indices = qwen
      ? stride >= 18
        ? Array.from({ length: 40 }, (_, i) => i)
        : [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39]
      : [0, 5, 18, 23]
    ctx.font = '500 ' + font + 'px Plex, monospace'
    for (const i of indices) {
      if (edgeY(i) > y + height - 5 || rowY(i) < top + 2) continue
      if (picked != null && Math.abs(rowY(i) - rowY(picked)) < 14) continue
      if (qwen && stride < 4 && i % 8) continue
      ctx.fillStyle = '#647588'
      ctx.fillText(String(!qwen && i >= 18 ? i + 24 : i), edge + outward * 18, edgeY(i))
    }
    if (picked != null) {
      ctx.font = '700 ' + (font + 1) + 'px Plex, monospace'
      ctx.fillStyle = accent
      ctx.fillText(String(active), edge + outward * 18, edgeY(picked))
    }
  }
  ctx.restore()
  return { x: anchor, y: center + (left ? span * tilt : 0) }
}

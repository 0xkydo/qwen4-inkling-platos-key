import {
  writes,
  formatValue,
  writeColors,
  streamColors,
  mapCell,
  reverseTensors,
} from './writes.js'
import { tensorPainter, weightTile, prefillTile, gold, ink, paper, blue } from './tensors.js'

const saved = [gold, '#804a16', '#ffe3b8']

const muted = '#54677a'
const ochre = '#854a14'
const teal = '#175871'
const fmt = (v, n = 6) => v.toFixed(n).replace('-', '−')
const f = Math.fround
const images = new WeakMap()

// As in the Inkling projection view, a pixel is a single channel, with
// the same row-major order on both faces. Color intensity is per tensor.
function texture(values, tile) {
  const versions = images.get(values) || new Map()
  if (versions.has(tile)) return versions.get(tile)
  const image = document.createElement('canvas')
  image.width = 64
  image.height = values.length / 64
  const c = image.getContext('2d')
  const max = Math.sqrt(values.reduce((s, v) => s + v * v, 0) / values.length) * 3
  c.fillStyle = tile[0]
  c.fillRect(0, 0, image.width, image.height)
  values.forEach((v, i) => {
    c.fillStyle = v > 0 ? tile[2] : tile[1]
    c.globalAlpha = Math.min(1, Math.abs(v) / max)
    c.fillRect(i % 64, i >> 6, 1, 1)
  })
  versions.set(tile, image)
  images.set(values, versions)
  return image
}

function prepare(d) {
  if (d.centered) return
  d.centered = d.input.map((x, i) => f(x - d.donorMean[i]))
  d.scaled = d.dot.map((x) => f(x * f(d.scale)))
  if (d.streams) {
    d.raw = Array.from({ length: 4 }, (_, s) => d.streams.slice(s * 2048, (s + 1) * 2048))
    for (const key of ['norm', 'gates', 'products'])
      d[key + 'Rows'] = d.raw.map((_, s) => d[key].slice(s * 2048, (s + 1) * 2048))
  } else d.reverseTensors = reverseTensors(d)
}

export function drawFlow(ctx, sample, hits, detail, ports, zoom, focus, gutter) {
  const { d, i, row, weight, reverse, stage } = sample
  prepare(d)
  const { plate, grid, poly } = tensorPainter(ctx)
  const F = ctx.getTransform()
  const ratio = ctx.canvas.width / ctx.canvas.getBoundingClientRect().width
  const aspect = F.d / F.a
  const editing = stage === 2
  const dotPhase = sample.phase ?? -1
  const magnified = Math.min(1, Math.max(0, (zoom - 24) / 12))

  function cell(u, v, length) {
    return Math.floor(u * 64) + 64 * Math.floor((v * length) / 64)
  }
  function hover(label, values) {
    return (u, v) => {
      const index = cell(u, v, values.length)
      return label + '[' + index + '] = ' + values[index]
    }
  }
  function hit(x, y, w, h, title, action, stream, hover) {
    if (detail < 0.28) return
    hits.push({
      x: (F.a * (x - w / 2) + F.e) / ratio,
      y: (F.d * (y - h / 2) + F.f) / ratio,
      w: (F.a * w) / ratio,
      h: (F.d * h) / ratio,
      title,
      hover,
      action,
      stream,
    })
  }
  function text(x, y, str, color = ink, size = 13, mono = false, back = null, bold = false) {
    const important = size >= 14
    ctx.save()
    // Let spacing follow the projection while keeping glyphs upright.
    const scale = Math.min(1.04, Math.max(important ? 0.57 : 0.51, aspect * 1.18))
    ctx.translate(x, y)
    ctx.scale(scale, scale / aspect)
    x = y = 0
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillStyle = color
    ctx.font =
      (bold ? '650 ' : '500 ') + size + 'px ' + (mono ? 'Plex, monospace' : 'Inter, sans-serif')
    if (back) {
      const w = ctx.measureText(str).width + 8
      ctx.fillStyle = back
      ctx.fillRect(x - w / 2, y - size * 0.63, w, size * 1.26)
      ctx.fillStyle = color
    }
    ctx.fillText(str, x, y)
    ctx.restore()
  }
  function number(x, y, str, color = ink, size = 13, back = paper) {
    ctx.save()
    if (!detail) return ctx.restore()
    ctx.globalAlpha *= detail
    text(x, y, str, color, size, true, back)
    ctx.restore()
  }
  function dot(x, y, color, r = 3) {
    ctx.beginPath()
    ctx.arc(x, y, r, 0, 2 * Math.PI)
    ctx.fillStyle = color
    ctx.fill()
    ctx.strokeStyle = 'white'
    ctx.lineWidth = 1
    ctx.stroke()
  }
  function wire(points, color = '#88aeba', w = 1.3) {
    poly(points, null, color, w, false)
  }
  function link(x, y, u, v, mid = (y + v) / 2, color) {
    wire(
      [
        [x, y],
        [x, mid],
        [u, mid],
        [u, v],
      ],
      color,
    )
  }
  function pulse(points, lo, hi, color) {
    const p = (dotPhase - lo) / (hi - lo)
    if (p >= 0 && p < 1) {
      const k = p * (points.length - 1),
        a = points[Math.floor(k)],
        b = points[Math.floor(k) + 1]
      dot(a[0] + (k % 1) * (b[0] - a[0]), a[1] + (k % 1) * (b[1] - a[1]), color, 5)
    }
  }
  function signal(points, lo, hi, color) {
    wire(points, paper, 3)
    wire(points, color, 1.6)
    pulse(points, lo, hi, color)
  }
  function tile(x, y, w, h, tone, stack = 1, values = null, selected = 0) {
    const [face, edge, mesh] = tone
    ctx.save()
    ctx.translate(x - w / 2, y - h / 2)
    const tilt = values ? 0 : 0.043
    ctx.transform(1, tilt, 0, 1, 0, (-tilt * w) / 2)
    for (let j = stack - 1; j >= 0; j--) {
      plate((a, b, z) => [a + 0.8 * z, b - 0.52 * z], 0, 0, w, h, face, edge, 3, j * 6)
    }
    if (values) {
      ctx.imageSmoothingEnabled = false
      const img = texture(values, tone)
      ctx.drawImage(img, 0, 0, w, h)
      if (selected == null) return ctx.restore()
      const u = (((selected % 64) + 0.5) * w) / 64
      const v = (((selected >> 6) + 0.5) * h) / img.height
      if (w > 32 && h > 10)
        wire(
          [
            [u, v],
            [u, h + 4],
            [w / 2, h + 11],
          ],
          gold,
          1.1,
        )
      ctx.strokeStyle = '#efffd1'
      ctx.lineWidth = 1
      ctx.strokeRect(u - 3, v - 3, 6, 6)
      dot(u, v, '#fbff9b', 1.6)
    } else grid(Math.ceil(w / 4), Math.ceil(h / 3), w, h, mesh, 0.47)
    ctx.restore()
  }
  function caption(x, y, label, color = ink, size = 13) {
    text(x, y, label, color, size, false, paper, true)
  }
  function trainingBox(x, y, w, h) {
    ctx.save()
    ctx.strokeStyle = '#9387be'
    ctx.fillStyle = '#eceaf5'
    ctx.lineWidth = 1.2
    ctx.fillRect(x, y, w, h)
    ctx.strokeRect(x, y, w, h)
    ctx.restore()
  }
  function op(x, y, symbol, color = blue) {
    ctx.beginPath()
    ctx.ellipse(x, y, 10, 10 / Math.max(0.85, aspect), 0, 0, 2 * Math.PI)
    ctx.fillStyle = paper
    ctx.fill()
    ctx.strokeStyle = color
    ctx.lineWidth = 1.5
    ctx.stroke()
    text(x, y, symbol, color, 14, false, null, true)
  }
  function vector(x, y, w, h, values, k, tag, tone = prefillTile, stream) {
    tile(x, y, w, h, tone, 1, values, k)
    const input = values.length === d.input.length
    hit(
      x,
      y,
      w,
      h,
      tag,
      (u, v, select) => {
        const a = cell(u, v, values.length)
        if (input) select(a)
        else select(d.strongest[a], a)
        return tag + '[' + a + '] = ' + values[a]
      },
      stream,
      hover(tag, values),
    )
  }
  if (!stage) {
    caption(600, 315, 'Two independent prompts', ink, 16)
    text(600, 345, 'No activation transferred', muted, 14)
    return
  }
  const [source, target] = reverse ? [ports[1], ports[0]] : ports
  const n = d.input.length.toLocaleString('en-US')
  const m = d.after.length.toLocaleString('en-US')
  const xs = reverse ? [467, 577, 707] : [458, 553, 647, 742]
  const [startX, startY] = source[0]
  if (reverse) drawInklingRead()
  else drawQwenRead()

  // Centering through mean restoration is fitted. BF16 rounding happens outside.
  const mapTop = reverse ? 217 : 231
  const mapBottom = reverse ? 574 : 577
  ctx.save()
  ctx.strokeStyle = '#b2aacb'
  ctx.lineWidth = 1.2
  ctx.strokeRect(410, mapTop, 392, mapBottom - mapTop)
  ctx.restore()
  caption(475, mapTop, 'Fitted map', weightTile[1], 14)
  const factor = reverse ? 's' : fmt(d.scale)
  text(500, reverse ? 248 : 254, factor + ' (x − μA) Rᵀ + μB', weightTile[0], reverse ? 14 : 12.5)
  hit(499, reverse ? 240 : 246, 172, reverse ? 56 : 42, 'Fitted map', () =>
    reverse
      ? 'Subtract the donor mean from the captured input. Project with R, multiply by the fitted scale, then add the recipient mean. Qwen4 receives the result after BF16 rounding.'
      : `Center Qwen4’s ${n}-element attention input on its donor mean. Multiply by Rᵀ (R is ${m} × ${n}), scale by ${f(d.scale)} in FP32 and add Inkling’s ${m}-element residual mean. Row ${row} gives ${d.mapped[row]} before BF16 rounding.`,
  )

  function drawInklingRead() {
    // Match the native states by number. Only the recorded attention input
    // crosses from Inkling into the fitted map.
    const { depth } = d.reverseTensors
    const readColor = '#e8f1f3'
    ctx.save()
    ctx.fillStyle = readColor
    ctx.fillRect(411, 2, 378, 145)
    ctx.restore()
    text(600, 12, 'Inkling depth read · step 12 · 3 × ' + n, teal, 14, false, null, true)
    caption(1014 - gutter / 2, 12, 'France · token ' + d.source.position, teal, 14)
    function marker(x, y, s, color) {
      dot(x, y, color, 8.5)
      text(x, y, String(s + 1), 'white', 11, false, null, true)
    }
    depth.forEach(({ name, values }, s) => {
      const x = xs[s]
      const [u, v] = source[s + 1]
      const color = [ochre, gold, blue][s]
      const chosen = sample.stream === s
      const labelX = x - [41, 33, 70][s]
      // The two bank slots share a narrow gap above the expert label.
      const badgeX = u + [22, 52, -23][s]
      const bankY = (source[1][1] + source[2][1]) / 2
      const badgeY = s === 2 ? v : bankY + (s ? 1 + 2 * focus : -5)
      // Dashed references identify the states inside Inkling. The solid
      // attention-input arrow below is the actual capture used by the map.
      const edge = 1213 - gutter + 12 * s
      const top = 33 - 10 * s
      // Clear the Step 6 marker even when the bank collapses at the first zoom stop.
      const laneY = s === 0 ? bankY - 10 : badgeY
      const reference =
        s < 2
          ? [
              [badgeX, badgeY],
              [badgeX + 10, laneY],
              [edge, laneY],
              [edge, top],
              [labelX, top],
              [labelX, 64],
            ]
          : [
              [badgeX, badgeY],
              [820, badgeY],
              [x + 46, 72],
            ]
      ctx.save()
      ctx.globalAlpha *= detail
      ctx.lineJoin = 'round'
      wire(reference, paper, 4)
      ctx.setLineDash([6, 3])
      wire(reference, color, chosen ? 2.6 : 1.5)
      ctx.restore()
      wire(
        [[u, v], ...(s === 1 ? [[badgeX - 15, v + 2]] : []), [badgeX, badgeY]],
        color,
        chosen ? 2.6 : 1.5,
      )
      marker(badgeX, badgeY, s, color)
      marker(labelX, 51, s, color)
      text(x + 8, 51, name, chosen ? teal : ink, s === 2 ? 11.8 : 12.5, false, null, true)
      const explain = () =>
        name +
        '[' +
        i +
        '] = ' +
        values[i] +
        (s === 2 ? '. This is the output of L12 entering L13.' : '.') +
        ' Inkling combines all three states to produce the captured attention input.'
      hit(badgeX, badgeY, 21, 18, name, explain, s)
      hit(x, 51, s === 2 ? 158 : 100, 21, name, explain, s)
      const path = [
        [x, 79],
        [x, 91],
        [600, 112],
      ]
      wire(path, chosen ? teal : '#82a9b5', chosen ? 2.4 : 1.4)
      vector(x, 72, 92, 16, values, i, name, s === 2 ? prefillTile : saved, s)
    })
    wire(
      [
        [600, 112],
        [600, 245],
      ],
      blue,
      1.7,
    )
    text(600, 98, 'RMSNorm on each state', teal, 12.5, false, readColor, true)
    text(600, 115, 'Learned query → softmax → weighted sum', teal, 13, false, readColor, true)
    text(600, 133, 'Individual depth weights unavailable', muted, 11.8, false, readColor)
    hit(
      600,
      115,
      365,
      55,
      'Inside Inkling · depth read',
      () =>
        'At the France token, Inkling RMS-normalizes the three states. A learned query scores them. Softmax turns those scores into weights for a sum of the normalized states. The run saved the resulting attention input. The preview has no individual weights for this token.',
    )
    // The native attention input and the center tile are the same capture.
    signal(
      [
        [startX, startY],
        [802, startY],
        [802, 177],
        [708, 177],
      ],
      0.15,
      0.23,
      blue,
    )
    dot(startX, startY, blue, 4)
    poly(
      [
        [701, 177],
        [710, 172],
        [710, 182],
      ],
      blue,
    )
    caption(600, 158, 'Captured attention input', teal, 13)
    vector(600, 177, 200, 16, d.input, i, 'Attention input')
    caption(450, 177, 'Input · ' + n, teal, 12.5)
    number(600, 198, 'x[' + i + '] = ' + formatValue(d.input[i]), teal, 12.5)
    hit(
      600,
      158,
      260,
      18,
      'Captured attention input',
      () =>
        'The fitted map starts with this recorded ' +
        n +
        '-channel depth read. Channel ' +
        i +
        ' holds ' +
        d.input[i] +
        '. All three states contributed inside Inkling.',
    )
  }

  function drawQwenRead() {
    const inputX = 399

    signal(
      [
        [startX, startY],
        [inputX, startY],
        [inputX, 30],
        [600, 30],
      ],
      0,
      0.08,
      blue,
    )
    dot(startX, startY, blue, 4)
    for (const x of xs) link(600, 30, x, 62, 30)
    caption(600, 11, 'Qwen4 · four residual streams', teal, 15)
    for (const [s, x] of xs.entries()) {
      const a = i + 2048 * s
      const chosen = s === sample.stream
      const raw = d.streams[a]
      const title = 'Stream ' + (s + 1)
      const stroke = chosen ? teal : '#7da4b3'
      wire(
        [
          [x, 62],
          [x, 176],
          [600, 181],
        ],
        stroke,
        chosen ? 2.4 : 1.2,
      )
      caption(x, 46, title, chosen ? teal : ink, 12)
      hit(
        x,
        115,
        86,
        145,
        title + ' · channel ' + i,
        () =>
          'Raw ' +
          raw +
          ' → RMSNorm and gain ' +
          d.norm[a] +
          ' × gate ' +
          d.gates[a] +
          ' → BF16 product ' +
          d.products[a] +
          '. The gate uses all four normalized streams.',
        s,
        (_u, v) => title + ' · ' + (v > 0.72 ? 'Product ' + d.products[a] : 'Input ' + raw),
      )
      vector(x, 64, 70, 15, d.raw[s], i, title, prefillTile, s)
      const reveal = chosen ? 1 : magnified
      ctx.save()
      ctx.globalAlpha *= 1 - reveal
      tile(x - 19, 132, 29, 11, prefillTile, 1, d.normRows[s], i)
      tile(x + 19, 132, 29, 11, weightTile, 1, d.gatesRows[s], i)
      wire(
        [
          [x - 19, 137],
          [x, 149],
          [x + 19, 137],
        ],
        blue,
      )
      text(x, 132, '×', ink, 11)
      ctx.restore()
      ctx.save()
      ctx.globalAlpha *= reveal
      number(x, 126, fmt(d.norm[a], 5), teal, 12)
      number(x, 144, '× ' + fmt(d.gates[a], 5), weightTile[0], 12)
      ctx.restore()
      tile(x, 160, 58, 9, prefillTile, 1, d.productsRows[s], i)
    }
    wire(
      [
        [xs[0], 106],
        [xs.at(-1), 106],
      ],
      weightTile[0],
      1.2,
    )
    caption(600, 106, 'RMSNorm with gain × sigmoid gate', weightTile[0], 13)
    hit(
      600,
      106,
      181,
      17,
      'How Qwen4 computes the gates',
      () =>
        'RMSNorm and learned gain apply to each stream. All 8,192 normalized values feed a down projection, division by 4, SiLU, an up projection and sigmoid. Each resulting gate multiplies its matching value.',
    )
    wire(
      [
        [600, 181],
        [600, 254],
      ],
      blue,
      1.7,
    )
    caption(600, 181, 'Mean of four products → BF16', teal, 13)
    vector(600, 200, 202, 15, d.input, i, 'Attention input')
    caption(447, 200, 'Mean x · ' + n, teal, 12.5)
    number(600, 219, 'x[' + i + '] = ' + formatValue(d.input[i]), teal, 12.5)
    hit(600, 181, 248, 18, 'Attention input · ' + n + ' channels', () => {
      const sum = xs.reduce((t, _, s) => t + d.products[s * 2048 + i], 0)
      return (
        'The four BF16 products sum to ' +
        sum +
        '. Divide by 4 to get ' +
        sum / 4 +
        '. Rounding to BF16 gives ' +
        d.input[i] +
        '.'
      )
    })
  }
  // One centered vector, one matrix multiplication, one global scale.
  // Effective rank describes the fitted matrix, never a third activation.
  link(600, 255, 500, 301, 273, blue)
  wire(
    [
      [694, 255],
      [600, 255],
    ],
    weightTile[0],
  )
  tile(737, 255, 84, 11, weightTile)
  caption(735, reverse ? 235 : 241, 'Donor mean', weightTile[1], 12)
  hit(
    737,
    252,
    95,
    36,
    'Donor mean · channel ' + i,
    () => 'Subtract ' + d.donorMean[i] + ' from ' + d.input[i] + ' at this channel.',
  )
  ctx.save()
  ctx.globalAlpha *= magnified
  number(738, 273, fmt(d.donorMean[i], 5), weightTile[0], 11.5)
  ctx.restore()
  op(600, 255, '−')
  hit(
    reverse ? 600 : 625,
    258,
    reverse ? 135 : 80,
    25,
    'Center the input',
    () =>
      d.input[i] +
      ' − (' +
      d.donorMean[i] +
      ') = ' +
      d.centered[i] +
      ' in FP32. The donor mean comes from the 724 training pairs.',
  )
  caption(500, 287, 'Centered · ' + n, teal)
  vector(500, 319, 154, 44, d.centered, i, 'Centered input')
  number(500, 358, fmt(d.centered[i], 6), teal, 12.5)
  // A block heatmap of R, distinct from the selected row of coefficients.
  const mx = 697,
    my = 347,
    mw = 154,
    mh = 54
  const x0 = mx - mw / 2,
    y0 = my - mh / 2
  ctx.save()
  trainingBox(591, 281, 202, 114)
  if (reverse) {
    text(mx, 293, 'R · ' + m + ' × ' + n, weightTile[1], 13.5, false, null, true)
    text(mx, 308, 'Procrustes · rank ' + d.rank, weightTile[0], 11.8)
  } else {
    text(mx, 293, 'Procrustes R · block RMS', weightTile[1], 12.6, false, null, true)
    text(mx, 308, '(fitted to reduce alignment error)', weightTile[0], 11.4)
  }
  const yy = y0 + ((row + 0.5) * mh) / d.after.length
  if (d.mapRms) {
    if (!d.mapImage) {
      const image = document.createElement('canvas')
      image.width = image.height = 64
      const painter = image.getContext('2d')
      const sorted = [...d.mapRms].sort((a, b) => a - b)
      const low = sorted[41],
        high = sorted[4054]
      d.mapRms.forEach((v, j) => {
        // Clip only the displayed contrast. Hover reads the original RMS.
        const t = Math.max(0, Math.min(1, (v - low) / (high - low)))
        painter.fillStyle =
          'rgb(' + [46 + 135 * t, 42 + 138 * t, 94 + 141 * t].map(Math.round).join(',') + ')'
        painter.fillRect(j % 64, j >> 6, 1, 1)
      })
      d.mapImage = image
    }
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(d.mapImage, x0, y0, mw, mh)
  } else tile(mx, my, mw, mh, weightTile)
  wire(
    [
      [x0, yy],
      [x0 + mw, yy],
    ],
    '#fbff9b',
    1.6,
  )
  const selectedX = x0 + ((i + 0.5) * mw) / d.input.length
  dot(selectedX, yy, gold, 2.7)
  if (reverse)
    text(
      mx,
      385,
      'Block RMS · ' + d.after.length / 64 + ' × ' + d.input.length / 64 + ' per cell',
      weightTile[1],
      11.6,
    )
  else text(mx, 385, m + ' × ' + n + ' · rank ' + d.rank, weightTile[1], 11.5, true)
  ctx.restore()
  hit(
    mx,
    my,
    mw,
    mh,
    'Fitted R · block RMS',
    (_u, v, select) => {
      const j = Math.min(d.after.length - 1, Math.floor(v * d.after.length))
      select(d.strongest[j], j)
      return (
        'Row ' +
        j +
        ' combines ' +
        n +
        ' inputs. Each cell summarizes ' +
        d.after.length / 64 +
        ' rows × ' +
        d.input.length / 64 +
        ' columns by RMS. Rank ' +
        d.rank +
        ' is a property of the fit.'
      )
    },
    undefined,
    d.mapRms
      ? (u, v) => {
          const b = mapCell(d, u, v)
          return (
            'R · rows ' +
            b.firstRow +
            '–' +
            (b.firstRow + b.rows - 1) +
            ' · cols ' +
            b.firstCol +
            '–' +
            (b.firstCol + b.cols - 1) +
            ' · RMS ' +
            fmt(b.rms, 6)
          )
        }
      : undefined,
  )
  hit(
    mx,
    299,
    200,
    35,
    'Procrustes fit',
    () =>
      'Fit on 724 paired activations to reduce alignment error in the retained directions. The scalar is estimated separately by cross-validation. The heatmap summarizes R by block RMS.',
  )
  // Expose the measured row as one face below the matrix.
  const c = d.centered[i],
    contribution = weight == null ? null : f(c * weight)
  wire(
    [
      [mx - mw / 2, yy],
      [610, yy],
      [610, 412],
      [680, 412],
    ],
    gold,
  )
  if (row === 0) {
    vector(695, 412, 149, 21, d.firstRow, i, 'R[0]', weightTile)
  } else {
    for (let a = 0; a < 3; a++) {
      const index = d.indices[3 * row + a]
      const x = 640 + a * 55
      number(
        x,
        412,
        'i' + index,
        index === i ? 'white' : weightTile[0],
        11,
        index === i ? weightTile[0] : '#e0e3ee',
      )
      hit(x, 412, 52, 21, 'Top term · input ' + index, (_x, _y, select) => {
        select(index)
        return (
          'Coefficient ' +
          d.coeffs[3 * row + a] +
          ' for row ' +
          row +
          '. Only the three largest contributions and full sum are saved for this row.'
        )
      })
    }
  }
  caption(695, 435, 'R row ' + row + ' · ' + n, weightTile[1], 12.5)
  if (!reverse || weight == null)
    number(
      695,
      450,
      weight == null ? 'Select a top term' : 'R[' + row + ',' + i + '] ' + fmt(weight, 7),
      weightTile[0],
      11.2,
    )
  for (let k = -6; k <= 6; k++) {
    const a = 500 + 10 * k
    wire(
      [
        [a, 367],
        [a, 392],
        [565 + 3 * k, 454],
        [595 + k, 463],
      ],
      '#84aebb99',
      0.85,
    )
  }
  link(695, 458, 600, 469, 458, weightTile[0])
  op(600, 468, 'Σ', weightTile[0])
  caption(494, 394, 'Input × coefficient', teal, 12)
  if (contribution != null)
    number(494, 412, fmt(c, 4) + ' × ' + fmt(weight, 5), weightTile[0], 11.5)
  caption(708, 465, 'Sum ' + n + ' terms', teal, 12)
  number(494, 431, contribution == null ? 'all ' + n : 'term ' + fmt(contribution, 6), ink, 11.5)
  hit(
    491,
    420,
    170,
    75,
    'Dot product · row ' + row,
    () =>
      (weight == null
        ? ''
        : fmt(c, 8) +
          ' × ' +
          fmt(weight, 8) +
          ' = ' +
          fmt(contribution, 8) +
          '. Other terms ≈ ' +
          fmt(d.dot[row] - contribution, 8) +
          '. ') +
      'Sum of all ' +
      n +
      ' products = ' +
      d.dot[row] +
      '.',
  )
  wire(
    [
      [600, 475],
      [600, reverse ? 604 : 587],
    ],
    blue,
    2,
  )
  caption(488, 492, 'Projected · ' + m, teal, 12.5)
  vector(600, 492, 106, 13, d.dot, row, 'Projected')
  if (!reverse) number(720, 492, fmt(d.dot[row], 7), teal, 12)
  const scaleY = reverse ? 515 : 521
  op(600, scaleY, '×')
  number(490, scaleY, 's = ' + fmt(d.scale), weightTile[0], 12)
  wire(
    [
      [543, scaleY],
      [589, scaleY],
    ],
    weightTile[0],
  )
  if (reverse) caption(720, scaleY, 'Fitted scale', weightTile[1], 12)
  else caption(488, 506, 'Fitted scale', weightTile[1], 11.5)
  hit(
    reverse ? 603 : 490,
    scaleY,
    reverse ? 356 : 124,
    reverse ? 22 : 26,
    'Fitted scalar',
    () =>
      'The shared scale is ' +
      f(d.scale) +
      '. The scaled value in this row is ' +
      d.scaled[row] +
      '.',
  )
  const addY = reverse ? 538 : 559
  op(600, addY, '+')
  if (reverse) {
    tile(508, addY, 71, 10, weightTile)
    wire(
      [
        [545, addY],
        [590, addY],
      ],
      weightTile[0],
    )
    caption(720, addY, 'Recipient mean', weightTile[1], 12)
    caption(483, 561, 'Output · ' + m, teal, 12.5)
    tile(600, 561, 106, 10, prefillTile, 1, d.mapped, row)
    caption(720, 561, 'FP32', teal, 12)
  } else {
    trainingBox(618, addY - 32, 175, 45)
    text(706, addY - 20, 'L06 output → L07 (step 6)', weightTile[0], 11.7)
    // The training matrix is schematic. Only its column means are in the preview.
    tile(762, addY, 42, 16, weightTile)
    tile(647, addY, 35, 9, weightTile, 1, d.recipientMean, row)
    for (const [from, to] of [
      [740, 668],
      [629, 611],
    ]) {
      wire(
        [
          [from, addY],
          [to, addY],
        ],
        weightTile[0],
        1.7,
      )
      poly(
        [
          [to, addY],
          [to + 7, addY - 4],
          [to + 7, addY + 4],
        ],
        weightTile[0],
      )
    }
    text(704, addY - 6, 'Mean', weightTile[1], 11.4, false, null, true)
    text(704, addY + 7, 'by channel', weightTile[0], 10.5)
    caption(490, addY - 15, 'Saved residual mean', weightTile[1], 12)
    number(490, addY + 2, fmt(d.recipientMean[row], 7), weightTile[0], 12)
  }
  hit(
    603,
    reverse ? 549 : 540,
    356,
    reverse ? 44 : 58,
    'Scale and restore the mean',
    () =>
      'Multiply ' +
      d.dot[row] +
      ' by ' +
      f(d.scale) +
      ' to get ' +
      d.scaled[row] +
      '. Add ' +
      d.recipientMean[row] +
      ' to get ' +
      d.mapped[row] +
      ' in FP32.',
  )
  if (!reverse) {
    const provenance = () =>
      'Inkling processed 724 PopQA questions independently with fixed weights. At each subject’s last token, the L06 output is the working residual entering L07 (step 6). The grid represents 724 × 2,304 values schematically. Each channel is the FP32 average across the training set. The live Germany prompt contributes nothing to this mean. Channel ' +
      row +
      ' is ' +
      d.recipientMean[row] +
      '.'
    hit(705.5, addY - 9.5, 175, 45, 'Precomputed recipient mean', provenance)
    hit(490, addY - 7, 148, 31, 'Precomputed recipient mean', provenance)
  }
  const lines = writes(sample)
  const copyReset = !reverse && lines[2].enabled
  const sourceValue = formatValue(d.after[row])
  hit(
    600,
    reverse ? 594 : 600,
    reverse ? 370 : 406,
    reverse ? 36 : 42,
    'BF16 write',
    () =>
      d.mapped[row] +
      ' in FP32 rounds to ' +
      d.after[row] +
      (reverse
        ? ' for Qwen4. The 8,192 BF16 values split into four consecutive groups of 2,048. Row ' +
          row +
          ' goes to stream ' +
          (1 + Math.floor(row / 2048)) +
          ', channel ' +
          (row % 2048) +
          '.'
        : ' in BF16. Each of the ' +
          m +
          ' values overwrites the matching channel in both Residual and Embedding. Channel ' +
          row +
          ' receives ' +
          d.after[row] +
          (copyReset
            ? ' in both live states and both reset copies.'
            : ' in both live states. The reset copies stay unchanged.')),
  )
  const rows = reverse ? [663, 670, 677, 684] : [619, 646, 673, 673]
  const routeStart = reverse ? 0.86 : 0.87
  const quarterWidth = 84
  const quarterCenter = (s) => 600 + (s - 1.5) * quarterWidth
  if (reverse) {
    // One continuous BF16 strip, laid out in stream order. Render each
    // quarter from the same recorded slice used at its destination.
    caption(600, 588, (editing ? 'BF16 write' : 'Proposed BF16 write') + ' · ' + m, teal, 13)
    for (const line of lines) {
      const x = quarterCenter(line.s)
      const selected = row === line.j
      tile(
        x,
        604,
        quarterWidth,
        10,
        prefillTile,
        1,
        d.reverseTensors.streams[line.s],
        selected ? line.channel : null,
      )
      const edge = x - quarterWidth / 2
      if (line.s)
        wire(
          [
            [edge, 598],
            [edge, 610],
          ],
          paper,
          1.5,
        )
    }
    hit(
      600,
      620,
      368,
      17,
      'Split into four streams',
      () =>
        'Qwen4 takes four consecutive groups of 2,048 values. Each replaces one residual stream before layer 11. At channel ' +
        (row % 2048) +
        ', streams A through D receive output rows ' +
        lines.map((line) => line.j).join(', ') +
        ', respectively.',
    )
  } else {
    // Repeat the same BF16 texture and selected channel at each destination.
    const output = (x, y) => tile(x, y, 106, 10, saved, 1, d.after, row)
    const bus = 426
    signal(
      [
        [600, 587],
        [600, 601],
        [bus, 601],
        [bus, rows[0]],
      ],
      0.77,
      0.82,
      gold,
    )
    output(600, 587)
    caption(482, 587, (editing ? 'Output' : 'Proposed') + ' · ' + m, ochre, 12.5)
    number(720, 587, 'BF16 ' + sourceValue, ochre, 11.8)
    for (const [s, y] of rows.slice(0, copyReset ? 3 : 2).entries()) {
      ctx.save()
      if (s === 2) ctx.setLineDash([4, 3])
      const path = [
        [bus, y],
        [464, y],
      ]
      if (s) path.unshift([bus, rows[s - 1]])
      signal(path, 0.82, 0.85, gold)
      signal(
        [
          [579, y],
          [779, y],
        ],
        0.85,
        routeStart,
        s < 2 ? writeColors[s] : gold,
      )
      ctx.restore()
      dot(bus, y, gold, 3)
      poly(
        [
          [471, y],
          [463, y - 4],
          [463, y + 4],
        ],
        gold,
      )
      output(526, y)
    }
    const resetSummary = copyReset ? 'Reset copies' : 'Reset copies unchanged'
    caption(684, rows[2], resetSummary, copyReset ? ochre : muted, 12.5)
    const resetValues = lines
      .slice(2)
      .map(({ name, before, value }) => name + ' ' + before + ' → ' + value)
      .join(' · ')
    hit(
      590,
      rows[2],
      390,
      19,
      resetSummary,
      () =>
        'Channel ' +
        row +
        ' · ' +
        resetValues +
        '. Inkling reloads these copies at steps 18 and 30.',
      undefined,
      () => resetValues,
    )
  }
  const side = reverse ? -1 : 1
  function badge(x, y, s, color) {
    dot(x, y, color, 8.3)
    text(x, y, lines[s].letter, 'white', 10.5, false, null, true)
  }
  function destinationHit(x, y, w, line, height = 19) {
    hit(
      x,
      y,
      w,
      height,
      line.name,
      (_a, _b, select) => {
        if (reverse) select(d.strongest[line.j], line.j)
        return line.detail
      },
      undefined,
      () =>
        line.name +
        ' · channel ' +
        line.channel +
        (reverse ? ' = ' : ' · ' + formatValue(line.before) + (line.enabled ? ' → ' : ' = ')) +
        formatValue(line.value),
    )
  }
  const labelX = reverse ? 351 : 856
  if (focus > 0) {
    ctx.save()
    ctx.globalAlpha *= focus
    if (!reverse) {
      caption(1014, 14, 'Germany · token ' + d.target.position + ' · channel ' + row, ink, 14)
      caption(1014, 560, 'Reset copies · reload at steps 18 and 30', ink, 13)
    } else
      caption(
        189,
        11,
        'Germany · token ' + d.target.position + ' · channel ' + (row % 2048),
        ink,
        14,
      )
    ctx.restore()
  }
  const slots = reverse ? [32, 53, 74, 95] : [42, 77, 593, 631]
  const leadX = reverse ? 421 : 779
  function streamSlice(x, y, line, color) {
    if (line.j === row) {
      ctx.save()
      ctx.strokeStyle = color
      ctx.lineWidth = 1.5
      ctx.strokeRect(x - 38, y - 8, 76, 16)
      ctx.restore()
    }
    tile(x, y, 70, 10, prefillTile, 1, d.reverseTensors.streams[line.s], line.channel)
  }
  // Live addresses terminate on the native painter's registered faces.
  // Use an independent rail for each edge, with no shortcuts through KV.
  lines.forEach((line) => {
    const { s, enabled, value, name } = line
    const resetSlot = !reverse && s >= 2
    const color = reverse ? streamColors[s] : enabled ? writeColors[s] : muted
    const y = rows[s]
    const rail = reverse ? 401 - 8 * s : 800 + 8 * Math.min(s, 2)
    const end = slots[s]
    if (enabled) {
      ctx.save()
      if (resetSlot) ctx.setLineDash([5, 3])
      if (focus > 0.01) {
        ctx.globalAlpha *= focus
        const path = [
          [rail, end],
          [labelX, end],
        ]
        if (resetSlot) {
          if (s === 2)
            signal(
              [
                [leadX, y],
                [rail, y],
                [rail, slots[3]],
              ],
              routeStart,
              0.91,
              gold,
            )
          if (s === 2) path.unshift([rail, slots[3]])
        } else path.unshift([leadX, y], [rail, y])
        if (reverse) path.push([target[s][0], end])
        signal(path, resetSlot ? 0.91 : routeStart, 0.96, color)
        if (resetSlot && s === 3) dot(rail, end, gold, 3)
      }
      ctx.restore()
    }
    if (!resetSlot) {
      const [tx, ty] = target[s]
      const turn = reverse ? tx : tx + (s ? 0 : 9)
      if (focus < 1) {
        ctx.save()
        ctx.globalAlpha *= 1 - focus
        // Approach the four adjacent Qwen inputs from above so the wires
        // stay separate even before the close-up labels appear.
        const via = reverse ? ty - 66 + 9 * s : ty
        signal(
          [[leadX, y], [rail, y], [rail, via], ...(reverse ? [[tx, via]] : []), [tx, ty]],
          routeStart,
          1,
          color,
        )
        ctx.restore()
      }
      if (focus > 0) {
        ctx.save()
        ctx.globalAlpha *= focus
        const path = [
          [turn, end + 1],
          [turn, ty - 21],
          [tx, ty],
        ]
        signal(path, 0.96, 1, color)
        if (reverse) {
          poly(
            [
              [tx, ty - 5],
              [tx - 4, ty - 13],
              [tx + 4, ty - 13],
            ],
            color,
          )
        } else {
          badge(turn, ty - 21, s, color)
          if (focus > 0.65) destinationHit(turn, ty - 21, 23, line)
        }
        ctx.restore()
      }
      dot(tx, ty, color, 3.3)
    }
    // The two live Inkling values remain available on hover and click.
    if (focus > 0) {
      ctx.save()
      ctx.globalAlpha *= focus
      const edge = reverse ? target[s][0] : labelX
      wire(
        [
          [edge, end],
          [reverse ? 104 : labelX + 307, end],
        ],
        enabled ? color + '7a' : '#ccd3d8',
      )
      badge(labelX, end, s, color)
      caption(labelX + side * (reverse ? 72 : resetSlot ? 85 : 53), end, name, color, 12)
      if (reverse) streamSlice(104, end, line, color)
      if (resetSlot) {
        number(labelX + 227, end, (enabled ? '← ' : '= ') + formatValue(value), color, 12.7)
        tile(1155, end, 32, 11, enabled ? saved : prefillTile)
        if (enabled)
          signal(
            [
              [1128, end],
              [1139, end],
            ],
            0.96,
            1,
            color,
          )
      }
      ctx.restore()
      if (focus > 0.65) destinationHit(labelX + side * 150, end, 340, line)
    }
    if (resetSlot) return
    if (reverse) {
      const x = 600 + (s - 1.5) * 92
      signal(
        [
          [quarterCenter(s), 610],
          [x, 622],
        ],
        0.77,
        0.81,
        color,
      )
      poly(
        [
          [x, 625],
          [x - 4, 619],
          [x + 4, 619],
        ],
        color,
      )
      signal(
        [
          [x - 22, 636],
          [x - 22, y],
          [leadX, y],
        ],
        0.81,
        routeStart,
        color,
      )
      streamSlice(x, 632, line, color)
      badge(x - 22, 650, s, color)
      text(x + 10, 650, '2,048', color, 12.5, false, paper, true)
      destinationHit(x, 642, 88, line, 36)
    } else {
      badge(629, y, s, color)
      caption(700, y, name, color, 12.5)
      destinationHit(590, y, 390, line)
    }
  })
  if (reverse) {
    if (dotPhase < 0 || dotPhase >= 0.77) return
    for (const x of xs)
      pulse(
        [
          [x, 79],
          [x, 91],
          [600, 112],
        ],
        0,
        0.12,
        blue,
      )
    pulse(
      [
        [600, 112],
        [600, 145],
      ],
      0.12,
      0.15,
      blue,
    )
    pulse(
      [
        [700, 177],
        [600, 177],
        [600, 255],
      ],
      0.23,
      0.32,
      blue,
    )
    pulse(
      [
        [600, 255],
        [600, 273],
        [500, 273],
        [500, 319],
        [500, 392],
        [565, 454],
        [600, 468],
      ],
      0.32,
      0.59,
      blue,
    )
    pulse(
      [
        [600, 468],
        [600, 492],
        [600, scaleY],
        [600, addY],
        [600, 561],
        [600, 604],
      ],
      0.59,
      0.77,
      blue,
    )
    return
  }
  if (dotPhase > 0.08 && dotPhase < 0.77) {
    const t = (dotPhase - 0.08) / 0.69
    if (t < 0.29) for (const x of xs) dot(x, 55 + t * 445, blue, 3)
    else if (t < 0.74) {
      const k = (t - 0.29) / 0.45
      if (k < 0.25) dot(600, 181 + k * 368, blue, 4)
      else if (k < 0.85) dot(500, 273 + (k - 0.25) * 272, blue, 4)
      else dot(500 + (k - 0.85) * 667, 436 + (k - 0.85) * 214, blue, 4)
    } else dot(600, 470 + (t - 0.74) * 500, gold, 4)
  }
}

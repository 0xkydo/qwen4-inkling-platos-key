// The layer interiors are the original two scene painters. The paired
// camera controls their scale and origin. Hooks only add outlines.
import { writes, writeColors, streamColors, depthLabels } from './writes.js'
import { paintQwen } from './model/qwen.js'
import { paintInkling } from './model/inkling.js'
import { ink, paper, blue, gold, tensorPainter } from './tensors.js'

// Interpolate the same physical layer centers and spacing across both
// levels of detail. The overview and native painters share these axes.
export function geometry(w, h, left, source, progress) {
  const width = ((left ? 353 : 356) * w) / 1200
  const scale =
    Math.min(width / (left ? 734 : 1695), h / (left ? 800 : 1470)) * (0.87 + 0.13 * progress)
  return {
    width,
    scale,
    center: h * (0.5 + (source ? -0.205 : 0.17) * progress),
    stride: scale * (left ? 476 : 824) * (0.51 + 0.49 * progress),
    stretch: 0.51 + 0.49 * progress,
  }
}

export function drawModels(ctx, w, h, route, sample, progress, detail, hits, focus, gutter) {
  const { poly } = tensorPainter(ctx)
  const transform = ctx.getTransform()
  const ratio = ctx.canvas.width / ctx.canvas.getBoundingClientRect().width
  const ports = []
  const sx = w / 1200,
    sy = h / 690
  const { stage, reverse, d, row, i } = sample
  for (const side of [0, 1]) {
    const left = side === 0,
      source = left !== reverse
    const site = route.sites[side]
    // Keep Inkling's inner edge fixed as the saved-state paths open on its right.
    const inset = !left && source ? gutter * detail : 0
    const x = (left ? 190 : 1014 - inset / 2) * sx
    const base = geometry(w * (1 - inset / 377), h, left, source, progress)
    const { width, stretch } = base
    const scale = base.scale * (1 + 0.042 * focus)
    const y = base.center * (1 - focus) + h * (left ? 0.49 : 0.475) * focus
    // Project the extra height inside each painter so glyphs stay upright.
    const fullHeight = (h * (left ? 0.64 : 0.58)) / (scale * (left ? 436 : 790))
    const isolated = 1 + detail * Math.max(0, 0.67 * fullHeight - 1)
    const expand = isolated + focus * (fullHeight - isolated)
    const stride = base.stride * expand
    ctx.save()
    ctx.beginPath()
    ctx.rect(x - width * 0.53, 0, width * 1.06, h)
    ctx.clip()
    let selected
    const radius = detail === 1 ? 0 : Math.min(site + 1, Math.ceil(h / stride) + 1)
    for (let delta = -radius; delta <= radius; delta++) {
      const index = site + delta
      const origin = y + delta * stride
      if (
        index < 0 ||
        index >= (left ? 40 : 24) ||
        origin < -stride * 0.63 ||
        origin > h + stride * 0.63
      )
        continue
      ctx.save()
      ctx.translate(x, origin)
      ctx.scale(1, stretch)
      if (delta) ctx.globalAlpha *= 0.29 * (1 - detail)
      const paint = left ? paintQwen : paintInkling
      const layer = paint(
        ctx,
        index,
        scale,
        source ? d.source.position : d.target.position,
        -1,
        !delta,
        expand,
      )
      if (!delta) selected = layer
      ctx.restore()
    }
    ctx.restore()
    const point = (a, b) => {
      const [u, v] = selected.pt(a, b)
      return [u + x, v * stretch + y]
    }
    function area(a, b, width, height, title, action, minHeight = 13) {
      if (detail < 0.28) return
      const [u, v] = point(a, b)
      const W = Math.max(width * scale, 13),
        H = Math.max(height * scale * stretch * expand, minHeight)
      hits.push({
        x: (transform.e + transform.a * (u - W / 2)) / ratio,
        y: (transform.f + transform.d * (v - H / 2)) / ratio,
        w: (W * transform.a) / ratio,
        h: (H * transform.d) / ratio,
        title,
        action,
      })
    }
    function ring(a, b, width, height, color, anchor = source ? Number(left) : 0.5) {
      const m = Math.max(1.8, 1.8 * sx) / scale
      const padY = m / expand
      const outline = [
        [a - m, b - padY],
        [a + width + m, b - padY],
        [a + width + m, b + height + padY],
        [a - m, b + height + padY],
      ].map((p) => point(...p))
      poly(outline, null, paper, 3.8)
      poly(outline, color + '26', color, 1.75)
      const [u, v] = point(a + width * anchor, b + height / 2)
      return [u / sx, v / sy]
    }
    // The original models label layers from 1. Keep the hook index explicit.
    if (!left) {
      const [u, v] = point(-782, -394)
      ctx.fillStyle = paper
      const size = Math.min(16, Math.max(8, 11 * sx))
      ctx.font = '500 ' + size + 'px Plex'
      ctx.textAlign = 'left'
      ctx.textBaseline = 'middle'
      const name = 'L' + String(site + 1).padStart(2, '0') + ' · P1 · Local'
      ctx.fillRect(u - 3, v - size * 0.7, ctx.measureText(name).width + 6, 1.4 * size)
      ctx.fillStyle = ink
      ctx.fillText(name, u, v)
    }
    if (left) {
      area(-160, -72, 340, 140, 'Qwen4 · attention weights', () =>
        source
          ? 'Layer 6 passes the gated read to Gated DeltaNet. Only that input vector feeds the fitted map. The recurrent state and projections stay in Qwen4.'
          : 'Qwen4 applies its own gate and projections after the residual write.',
      )
      area(
        236,
        -100,
        156,
        83,
        source ? 'Recurrent state' : 'Key and value cache',
        () =>
          'Qwen4 keeps its own memory. No attention parameters or cache entries cross between models.',
      )
      area(
        20,
        111,
        650,
        167,
        'Expert weights',
        () => 'The router and experts remain unchanged. Expert tiles show shapes only.',
      )
      for (let s = 0; s < 4; s++) {
        const k = s * 2048 + (source ? i : row % 2048)
        area((s - 1.5) * 27, -186, 25, 22, 'Stream ' + (s + 1), (_x, _y, select) => {
          if (!source) select(d.strongest[k], k)
          return source
            ? 'Channel ' +
                i +
                ' holds ' +
                d.streams[k] +
                '. RMSNorm and gain give ' +
                d.norm[k] +
                '. Its gate is ' +
                d.gates[k] +
                '. The product rounds to ' +
                d.products[k] +
                '.'
            : writes(sample)[s].detail
        })
      }
      if (source)
        area(
          -118,
          -146,
          120,
          30,
          'Gated read',
          () =>
            'Mean of the four BF16 products for each channel. The map receives this single 2,048-channel attention input. Channel ' +
            i +
            ' is ' +
            d.input[i] +
            '.',
        )
      if (stage) {
        if (source) {
          ring(-169.5, -150.5, 103, 9, blue)
          if (sample.stream != null) ring((sample.stream - 1.5) * 27 - 11.5, -191, 23, 10, blue)
        }
        ports[side] = source
          ? [ring(-54, -192, 108, 12, blue)]
          : writes(sample).map(({ s }) =>
              ring((s - 1.5) * 27 - 11.5, -191.5, 23, 11, streamColors[s]),
            )
      }
    } else {
      area(
        440,
        -157,
        529,
        180,
        'Inkling · KV cache',
        () =>
          'Inkling computes its own K and V from the depth read. Both pass through Conv4. Keys are clipped and values RMS-normalized before caching. No KV entries are transferred.',
      )
      area(
        -368,
        -145,
        716,
        234,
        'Inkling · attention',
        () =>
          'Inkling reads its residual and saved states, then projects its own Q, K and V with unchanged weights.',
      )
      area(
        425,
        220,
        470,
        255,
        'Inkling · expert bank',
        () => 'The swap leaves the 128 expert weights and the router unchanged.',
      )
      ports[side] = []
      function port({ x, y, width, height }, title, color, action, minHeight, anchor) {
        area(x + width / 2, y + height / 2, width, height, title, action, minHeight)
        if (stage) ports[side].push(ring(x, y, width, height, color, anchor))
      }
      // Native tensor boxes use a local origin. Bank faces already use layer coordinates.
      function tensor(name) {
        const box = selected.boxes.get(name)
        return { ...box, x: box.x - 366 }
      }
      const embed = selected.faces.get(10)
      if (embed?.title !== 'Embed') throw Error('Missing Inkling embedding')
      if (source) {
        port(
          tensor('attnInput'),
          'Attention input',
          blue,
          () =>
            `The map uses Inkling’s captured step 12 depth read. Channel ${i} is ${d.input[i]}. Individual depth weights are unavailable for this token.`,
        )
        // Match the capture order in depthInputs. The third bank slot is still pending.
        const step6 = selected.faces.get(11)
        if (step6?.title !== 'L06') throw Error('Missing Inkling step 6 residual')
        // Keep adjacent saved states independently clickable at intermediate zoom.
        const bankHeight = Math.min(13, (step6.y - embed.y) * scale * stretch * expand)
        const inputs = [
          [embed, gold, 'The normalized embedding', bankHeight],
          [step6, gold, 'The saved L06 output', bankHeight],
          [tensor('input'), blue, 'The L12 output entering L13 (step 12)'],
        ]
        inputs.forEach(([face, color, description, minHeight], s) => {
          const value = d.depthInputs[s * d.input.length + i]
          port(
            face,
            depthLabels[s],
            color,
            () => `${description} feeds Inkling’s depth read. Channel ${i} holds ${value}.`,
            minHeight,
            s < 2 ? 1 : 0,
          )
        })
      } else {
        const live = writes(sample)
        port(tensor('input'), live[0].name, writeColors[0], () => live[0].detail)
        port(embed, live[1].name, writeColors[1], () => live[1].detail)
      }
    }
  }
  return ports
}

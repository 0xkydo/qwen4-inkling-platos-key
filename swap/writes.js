// The three states explain Inkling's internal read. Only the captured read
// enters the fitted map. Qwen receives consecutive slices of its BF16 output.
export const depthLabels = ['Embedding', 'Step 6', 'Previous layer output']

export function reverseTensors(d) {
  const depth = depthLabels.map((name, s) => ({
    name,
    values: d.depthInputs.slice(s * d.input.length, (s + 1) * d.input.length),
  }))
  const streams = Array.from({ length: 4 }, (_, s) => d.after.slice(s * 2048, (s + 1) * 2048))
  return { depth, streams }
}

// Every label, control and connection uses the same zero-based output row.
// The two reset buffers are outside the native layer. At the first loop
// boundary they start as references to hs and bs, before independent writes.
export function writes({ d, row, reset, reverse, stage }) {
  return ['A', 'B', 'C', 'D'].map((letter, s) => {
    const channel = reverse ? row % 2048 : row
    const j = reverse ? s * 2048 + channel : row
    const before = !reverse && s % 2 ? d.snapshot[j] : d.before[j]
    const enabled = !!stage && (reverse || s < 2 || reset)
    const value = enabled ? d.after[j] : before
    const name = reverse
      ? 'Stream ' + (s + 1)
      : ['Residual', 'Embedding', 'Reset residual', 'Reset embedding'][s]
    const slot = reverse ? 'stream[' + s + ']' : ['hs', 'bs[0]', 'pre_loop_hs', 'pre_loop_bs[0]'][s]
    const detail =
      slot +
      ' · Germany token ' +
      d.target.position +
      ' · channel ' +
      channel +
      '. ' +
      (enabled
        ? (stage === 2 ? 'Wrote ' : 'Proposed ') +
          value +
          ' over ' +
          before +
          ' from row ' +
          j +
          '.'
        : 'Unchanged at ' + before + '.') +
      (!reverse && s === 1
        ? ' Slot 0 originally holds the RMS-normalized token embedding that enters layer 0.'
        : '') +
      (!reverse && s >= 2
        ? ' Inkling restores this ' + (s === 2 ? 'residual' : 'embedding') + ' at steps 18 and 30.'
        : '')
    return { letter, s, j, channel, before, value, enabled, name, slot, detail }
  })
}

export const formatValue = (v) =>
  (String(v).length <= 10 ? String(v) : v.toPrecision(6)).replace('-', '−')
export const streamColors = ['#146781', '#37849a', '#21617b', '#2b7c84']
export const writeColors = ['#146781', '#a15e17', '#146781', '#a15e17']

// Overview cells cover the entire fitted matrix in 64 × 64 contiguous blocks.
export function mapCell(d, u, v) {
  const bin = (t) => Math.min(63, Math.max(0, Math.floor(t * 64)))
  const r = bin(v),
    c = bin(u)
  const rows = d.after.length / 64,
    cols = d.input.length / 64
  return { firstRow: r * rows, firstCol: c * cols, rows, cols, rms: d.mapRms[r * 64 + c] }
}

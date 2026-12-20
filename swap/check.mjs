import { writes, mapCell, formatValue, reverseTensors } from './writes.js'
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'

const read = (file) => readFileSync(new URL(file, import.meta.url), 'utf8')
const file = process.argv.includes('--local') ? 'values.json' : 'examples/france-germany.json'
const data = JSON.parse(read(file))
const blog = read('../blog/index.html')
const maps = JSON.parse(blog.match(/const directMaps=(.*)/)[1])
const f32 = Math.fround
const buffer = new Float32Array(1)
const bits = new Uint32Array(buffer.buffer)
function bf16(n) {
  buffer[0] = n
  bits[0] = (bits[0] + 0x7fff + ((bits[0] >>> 16) & 1)) & 0xffff0000
  return buffer[0]
}

assert.equal(data.length, 2)
for (const [direction, run] of data.entries()) {
  const [input, rank, output] = maps[direction]
  assert.equal(run.input.length, input)
  assert.equal(run.donorMean.length, input)
  assert.equal(run.firstRow.length, input)
  assert.equal(run.rank, rank)
  assert.equal(run.source.text.trim(), 'France')
  assert.equal(run.target.text.trim(), 'Germany')
  for (const key of ['before', 'after', 'mapped', 'strongest', 'dot', 'recipientMean', 'weight']) {
    assert.equal(run[key].length, output)
  }
  for (const v of [...run.input, ...run.before, ...(run.snapshot || []), ...(run.streams || [])]) {
    assert.ok(Number.isFinite(v))
    assert.equal(bf16(v), v)
  }
  for (let j = 0; j < output; j++) {
    const i = run.strongest[j]
    assert.ok(Number.isInteger(i) && i >= 0 && i < input)
    assert.ok(Number.isFinite(run.weight[j] * (run.input[i] - run.donorMean[i])))
    const mapped = f32(run.recipientMean[j] + f32(f32(run.scale) * run.dot[j]))
    assert.ok(Number.isFinite(mapped))
    assert.equal(mapped, run.mapped[j])
    assert.equal(bf16(mapped), run.after[j])
  }
  console.log(input + ' → ' + output + ' · FP32 output and BF16 rounding verified for every row')
}
assert.equal(data[0].snapshot.length, 2304)
assert.equal(data[0].input.length, 2048)
assert.equal(data[0].after.length, 2304)
const reverseRun = data[1]
const { depth, streams } = reverseTensors(reverseRun)
assert.deepEqual(
  depth.map(({ values }) => values.length),
  [2304, 2304, 2304],
)
assert.deepEqual(
  depth.flatMap(({ values }) => values),
  reverseRun.depthInputs,
)
assert.notDeepEqual(depth[2].values, reverseRun.input)
assert.deepEqual(
  streams.map((values) => values.length),
  [2048, 2048, 2048, 2048],
)
assert.deepEqual(streams.flat(), reverseRun.after)
console.log('Verified Inkling depth inputs and four contiguous Qwen4 write slices')
for (const key of ['streams', 'norm', 'gates', 'products']) {
  assert.equal(data[0][key].length, 4 * data[0].input.length)
}

// Reproduce Qwen4's BF16 channel-wise gated read from the four streams.
const q = data[0]
for (let i = 0; i < 2048; i++) {
  let sum = 0
  for (let s = 0; s < 4; s++) {
    const k = s * 2048 + i
    assert.ok(q.gates[k] >= 0 && q.gates[k] <= 1)
    const product = bf16(q.norm[k] * q.gates[k])
    assert.equal(product, q.products[k])
    sum += product
  }
  assert.equal(bf16(sum / 4), q.input[i])
  assert.equal(q.replayRead[i], q.input[i])
}
console.log('All 2,048 gated attention input values match the capture')
for (const run of data) {
  const contribution = (i, w) => f32(f32(run.input[i] - run.donorMean[i]) * w)
  const terms = run.firstRow.map((v, i) => contribution(i, v))
  const indices = terms.map((_, i) => i).sort((a, b) => Math.abs(terms[b]) - Math.abs(terms[a]))
  assert.deepEqual(indices.slice(0, 3), run.indices.slice(0, 3))
  // The native GEMM reduces in a different order from a serial JS sum.
  assert.ok(Math.abs(terms.reduce((a, b) => a + b, 0) - run.dot[0]) < 1e-6)
  for (let j = 0; j < run.after.length; j++) {
    const k = 3 * j
    assert.equal(run.indices[k], run.strongest[j])
    assert.equal(run.coeffs[k], run.weight[j])
    let prev = Infinity
    for (let a = k; a < k + 3; a++) {
      const i = run.indices[a]
      if (!j) assert.equal(run.firstRow[i], run.coeffs[a])
      const t = Math.abs(contribution(i, run.coeffs[a]))
      assert.ok(t <= prev)
      prev = t
    }
  }
}
console.log('Verified both full first rows and the ordering of the saved contributions')

for (const [direction, d] of data.entries()) {
  const reverse = !!direction
  assert.equal(d.mapRms.length, 4096)
  const { rows, cols } = mapCell(d, 0, 0)
  assert.equal(rows * 64, d.after.length)
  assert.equal(cols * 64, d.input.length)
  let energy = 0
  for (const [index, rms] of d.mapRms.entries()) {
    const r = index >> 6,
      c = index % 64
    assert.ok(Number.isFinite(rms) && rms >= 0)
    assert.deepEqual(mapCell(d, (c + 0.5) / 64, (r + 0.5) / 64), {
      firstRow: r * rows,
      firstCol: c * cols,
      rows,
      cols,
      rms,
    })
    energy += rms * rms * rows * cols
  }
  // The squared Frobenius norm of a partial isometry equals its rank.
  assert.ok(Math.abs(energy - d.rank) < 0.001)
  for (let row = 0; row < d.after.length; row++) {
    for (const reset of [true, false]) {
      const destinations = writes({ d, row, reverse, reset, stage: 2 })
      assert.equal(destinations.length, 4)
      for (const [s, line] of destinations.entries()) {
        const j = reverse ? 2048 * s + (row % 2048) : row
        const before = !reverse && s % 2 ? d.snapshot[j] : d.before[j]
        const active = reverse || s < 2 || reset
        assert.equal(line.j, j)
        assert.equal(line.before, before)
        assert.equal(line.enabled, active)
        assert.equal(line.value, active ? d.after[j] : before)
        if (reverse) assert.equal(line.value, streams[s][line.channel])
        assert.equal(bf16(Number(formatValue(line.value).replace('−', '-'))), line.value)
      }
    }
  }
}
console.log('Verified both heatmaps and every destination with reset copies on and off')

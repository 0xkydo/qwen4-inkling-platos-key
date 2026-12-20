// Position counts completed predictions, plus progress into the next one.
// Prediction 0 is the whole prompt. Its output is the first decode input.
const PREFILL_SHARE = 20
// Scale prompt playback more gently than decode, even at hardware speeds.
export const prefillSeconds = (rate) => 20 * Math.sqrt(0.1 / rate)

export function advance(position, seconds, rate, length) {
  if (position < 1) {
    const duration = prefillSeconds(rate)
    const left = (1 - position) * duration
    if (seconds < left) return position + seconds / duration
    seconds -= left
    position = 1
  }
  return Math.min(length, position + seconds * rate)
}

// One embedding stage, then each decoder visit, then output projection.
export function createClock(visits) {
  const stages = visits + 2
  function stepClock(position, length) {
    const index = Math.min(Math.floor(position), length - 1)
    // At completion the cursor remains inside the output projection.
    const progress = Math.min(stages - 1e-6, (position - index) * stages)
    return { index, progress, visit: Math.floor(progress) - 1 }
  }

  return { stages, stepClock }
}

// Give prefill a stable, scrubbable segment independent of recording length.
export const timelinePercent = (position, length) =>
  position < 1
    ? PREFILL_SHARE * position
    : PREFILL_SHARE + ((position - 1) / (length - 1)) * (100 - PREFILL_SHARE)

export const timelinePosition = (percent, length) =>
  percent < PREFILL_SHARE
    ? percent / PREFILL_SHARE
    : 1 + ((percent - PREFILL_SHARE) / (100 - PREFILL_SHARE)) * (length - 1)

// Keys and values join the layer/pass cache after projection, before the
// query reads it. The exact within-layer timing is illustrative.
export function cacheLength(v, progress, index, promptLength) {
  if (progress >= v + 1.25) return promptLength + index
  return index === 0 ? 0 : promptLength + index - 1
}

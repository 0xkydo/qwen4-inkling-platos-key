const $ = (id) => document.getElementById(id)
export function channels(canvas, redraw, clearNote) {
  let records, d, pick
  const picks = [{ row: 0 }, { row: 0 }]
  const input = $('inputChannel'),
    output = $('outputChannel')
  const hits = []
  const hint = $('hint')
  const local = new URLSearchParams(location.search).get('data') === 'local'
  const file = local ? './values.json' : './examples/france-germany.json'
  fetch(new URL(file, import.meta.url))
    .then((response) => {
      if (!response.ok) throw new Error('Could not load ' + file)
      return response.json()
    })
    .then(
      (values) => {
        records = values
        redraw()
      },
      () => {
        $('missing').textContent = local
          ? 'Local capture unavailable. Check swap/values.json or remove data=local.'
          : 'Example unavailable. Serve the complete repository over HTTP.'
        $('missing').hidden = false
        $('zoom').hidden = true
        canvas.style.cursor = 'default'
        canvas.setAttribute('aria-description', 'The example values could not load. Reload to inspect individual channels.')
      },
    )

  function select(i, row = pick.row) {
    clearNote()
    pick.row = row
    pick.i = i
    input.value = i
    output.value = row
    redraw()
  }
  input.oninput = () => {
    if (d && input.value && input.validity.valid) select(+input.value)
  }
  output.oninput = () => {
    if (d && output.value && output.validity.valid)
      select(d.strongest[+output.value], +output.value)
  }
  for (const field of [input, output])
    field.onchange = () => {
      if (!field.validity.valid || !field.value) field.value = field === input ? pick.i : pick.row
    }
  $('largest').onclick = () => select(d.strongest[pick.row])
  function at(e) {
    return hits.findLast(
      (h) => e.offsetX >= h.x && e.offsetX < h.x + h.w && e.offsetY >= h.y && e.offsetY < h.y + h.h,
    )
  }
  canvas.onpointermove = (e) => {
    const hit = at(e)
    canvas.style.cursor = hit ? 'pointer' : 'zoom-in'
    hint.hidden = !$('note').hidden || !hit || e.buttons !== 0 || e.pointerType === 'touch'
    if (!hint.hidden) {
      const u = (e.offsetX - hit.x) / hit.w
      const v = (e.offsetY - hit.y) / hit.h
      hint.textContent = hit.hover?.(u, v) ?? hit.title
      hint.style.left =
        Math.max(0, Math.min(canvas.clientWidth - hint.offsetWidth, e.offsetX + 10)) + 'px'
      hint.style.top = Math.max(0, e.offsetY - 39) + 'px'
    }
  }
  $('note').onclick = () => ($('note').hidden = true)
  canvas.onpointerleave = () => (hint.hidden = true)
  canvas.onclick = (e) => {
    const hit = at(e)
    if (e.defaultPrevented) return
    if (!hit) {
      if (!$('note').hidden) {
        $('note').hidden = true
        e.preventDefault()
      }
      return
    }
    e.preventDefault()
    hint.hidden = true
    pick.stream = hit.stream
    const detail = hit.action?.((e.offsetX - hit.x) / hit.w, (e.offsetY - hit.y) / hit.h, select)
    if (detail) {
      $('note').querySelector('h2').textContent = hit.title
      $('note').querySelector('p').textContent = detail
      const note = $('note')
      note.hidden = false
      note.style.left =
        Math.max(
          0,
          Math.min(canvas.clientWidth - note.offsetWidth, e.offsetX - note.offsetWidth / 2),
        ) + 'px'
      const top = e.offsetY > note.offsetHeight + 20 ? e.offsetY - note.offsetHeight - 16 : e.offsetY + 16
      note.style.top = Math.max(0, Math.min(top, canvas.clientHeight - note.offsetHeight)) + 'px'
      redraw()
    }
  }
  return {
    hits,
    update(route, stage, reset) {
      hits.length = 0
      if (!records) return
      const rev = +route.reverse
      if (d !== records[rev]) {
        d = records[rev]
        pick = picks[rev]
        pick.i ??= d.strongest[pick.row]
        input.max = d.input.length - 1
        output.max = d.after.length - 1
        input.value = pick.i
        output.value = pick.row
      }
      const { i, row } = pick
      const k = d.indices.slice(row * 3, row * 3 + 3).indexOf(i)
      const weight = row === 0 ? d.firstRow[i] : k >= 0 ? d.coeffs[row * 3 + k] : null
      const msg =
        'Input ' +
        i +
        ' = ' +
        d.input[i] +
        '. Row ' +
        row +
        ' = ' +
        d.mapped[row] +
        '. Before ' +
        d.before[row] +
        ', ' +
        (!stage ? 'no write' : stage === 1 ? 'proposed ' + d.after[row] : 'written ' + d.after[row])
      if ($('live').textContent !== msg) $('live').textContent = msg
      return { d, i, row, weight, stage, reset, stream: pick.stream, reverse: route.reverse }
    },
  }
}

const $ = (id) => document.getElementById(id)
const clamp = (level) => Math.max(1, Math.min(120, level))
export const focusZoom = 6.8
export const layerZoom = 24
const stops = [focusZoom, layerZoom]

export function camera(scene, change) {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const view = { level: 1, focusX: 0.5, focusY: 0.5, extraX: 0, extraY: 0, to }
  const diagram = $('diagram')
  let target = 1
  let frame

  let drag,
    moved = false
  const bound = (x) => Math.max(0, Math.min(1, x))
  function focus(clientX, clientY) {
    const r = diagram.getBoundingClientRect()
    if (!Number.isFinite(clientX + clientY)) return
    const u = bound((clientX - r.left) / r.width)
    view.anchor = true
    const v = bound((clientY - r.top) / r.height)
    view.pointerX = r.width < 970 && !view.extraX ? (u < 0.34 ? 0 : u > 0.66 ? 1 : 0.5) : u
    view.pointerY = v
    if (!view.extraX) view.focusX = view.pointerX
    if (!view.extraY) view.focusY = view.pointerY
  }
  diagram.addEventListener('pointerdown', (e) => {
    moved = false
    if (!e.isPrimary || e.button !== 0) {
      drag = null
      return
    }
    drag = { x: e.clientX, y: e.clientY, fx: view.focusX, fy: view.focusY }
    diagram.setPointerCapture(e.pointerId)
  })
  diagram.addEventListener('pointermove', (e) => {
    if (!drag || !e.isPrimary) return
    const dx = drag.x - e.clientX,
      dy = drag.y - e.clientY
    if (Math.hypot(dx, dy) < 4 && !moved) return
    moved = true
    view.anchor = false
    diagram.style.cursor = 'grabbing'
    if (view.extraX) view.focusX = bound(drag.fx + dx / view.extraX)
    if (view.extraY) view.focusY = bound(drag.fy + dy / view.extraY)
    change()
  })
  diagram.onpointerup = diagram.onpointercancel = () => {
    drag = null
  }
  diagram.addEventListener(
    'click',
    (e) => {
      if (moved) e.preventDefault()
      // Clicking a value only sets the anchor for a subsequent zoom.
      else focus(e.clientX, e.clientY)
    },
    true,
  )
  function controls() {
    $('home').textContent = +view.level.toFixed(1) + '×'
    $('in').disabled = view.level === 120
    $('out').disabled = view.level === 1
  }

  // Interpolate magnification in octaves so each doubling feels equally fast.
  function to(level, duration = 420) {
    cancelAnimationFrame(frame)
    target = clamp(level)
    const from = view.level
    if (target === from) return
    const start = performance.now()
    function tick(now) {
      const t =
        !duration || reduced.matches ? 1 : Math.max(0, Math.min(1, (now - start) / duration))
      view.level = t === 1 ? target : from * (target / from) ** (t * t * (3 - 2 * t))
      if (t < 1) frame = requestAnimationFrame(tick)
      controls()
      change()
    }
    frame = requestAnimationFrame(tick)
  }

  // Stop at the first crossing, including when one wheel event spans both.
  function step(level, duration) {
    for (const stop of stops) {
      if ((target < stop && level >= stop) || (target > stop && level <= stop)) level = stop
    }
    if (level !== target) to(level, duration)
  }

  controls()
  $('home').onclick = () => to(1)
  $('in').onclick = () => step(target * 2, 260)
  $('out').onclick = () => step(target / 2, 260)
  scene.addEventListener('click', (e) => {
    if (e.target !== diagram || e.defaultPrevented) return
    if (target === layerZoom && view.level !== target) return
    step(target < layerZoom ? layerZoom : target * 1.4, 650)
  })

  // Discard momentum at the stop. A new gesture or a reversal releases it.
  let heldDirection = 0
  function zoomBy(factor) {
    const direction = Math.sign(factor - 1)
    if (!direction || (stops.includes(target) && heldDirection === direction)) return
    step(target * factor, 0)
    heldDirection = stops.includes(target) ? direction : 0
  }
  const control = (e) => e.target.closest('button, input, select, label, a')
  let lastWheel = -Infinity
  let gesture = 0
  scene.addEventListener(
    'wheel',
    (e) => {
      if (control(e) || !e.deltaY) return
      if (target === 1 && e.deltaY > 0 && !e.ctrlKey) return
      e.preventDefault()
      if (gesture) return
      // Let a trackpad coast to rest before another scroll can leave 24×.
      if (e.timeStamp - lastWheel > (target === layerZoom ? 480 : 180)) heldDirection = 0
      lastWheel = e.timeStamp
      focus(e.clientX, e.clientY)
      const pixels =
        e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? scene.clientHeight : 1)
      const speed = target >= layerZoom ? 0.0014 : target >= focusZoom ? 0.0022 : 0.003
      zoomBy(Math.exp(-pixels * speed * (e.ctrlKey ? 4 : 1)))
    },
    { passive: false },
  )

  // One finger pans across the layers. Pinch to change magnification.
  diagram.style.touchAction = 'none'
  const distance = ([a, b]) => Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
  let pinch = 0
  scene.addEventListener(
    'touchstart',
    (e) => {
      if (e.touches.length !== 2 || control(e)) return
      e.preventDefault()
      const [a, b] = e.touches
      focus((a.clientX + b.clientX) / 2, (a.clientY + b.clientY) / 2)
      heldDirection = 0
      pinch = distance(e.touches)
    },
    { passive: false },
  )
  scene.addEventListener(
    'touchmove',
    (e) => {
      if (!pinch || e.touches.length !== 2) return
      e.preventDefault()
      const next = distance(e.touches)
      zoomBy(next / pinch)
      pinch = next
    },
    { passive: false },
  )
  for (const type of ['touchend', 'touchcancel']) {
    scene.addEventListener(type, () => {
      pinch = 0
    })
  }

  // Safari reports trackpad pinch via GestureEvent instead of Ctrl+wheel.
  scene.addEventListener('gesturestart', (e) => {
    if (control(e)) return
    e.preventDefault()
    focus(e.clientX, e.clientY)
    heldDirection = 0
    gesture = 1
  })
  scene.addEventListener('gesturechange', (e) => {
    if (!gesture || pinch) return
    e.preventDefault()
    zoomBy(e.scale / gesture)
    gesture = e.scale
  })
  scene.addEventListener('gestureend', () => {
    gesture = 0
  })
  return view
}

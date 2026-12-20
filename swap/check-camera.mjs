import assert from 'node:assert/strict'
import { camera } from './camera.js'

function element() {
  const handlers = {}
  return {
    style: {},
    closest: () => null,
    getBoundingClientRect: () => ({ width: 1200, height: 700, left: 0, top: 0 }),
    addEventListener(type, handler) {
      handlers[type] = handler
    },
    emit(type, props) {
      handlers[type]({ target: diagram, preventDefault() {}, ...props })
    },
  }
}
const diagram = element()
const scene = element()
const buttons = { home: {}, in: {}, out: {} }
globalThis.document = { getElementById: (id) => (id === 'diagram' ? diagram : buttons[id]) }
globalThis.matchMedia = () => ({ matches: false })
const frames = new Set()
globalThis.requestAnimationFrame = (fn) => {
  frames.add(fn)
  return fn
}
globalThis.cancelAnimationFrame = (fn) => frames.delete(fn)
function settle() {
  const now = performance.now() + 1000
  for (const frame of [...frames]) {
    frames.delete(frame)
    frame(now)
  }
  assert.equal(frames.size, 0, 'zoom remains at the selected level')
  return view.level
}
const view = camera(scene, () => {})
const wheel = (timeStamp, deltaY, ctrlKey = false) =>
  scene.emit('wheel', { timeStamp, deltaY, ctrlKey })

scene.emit('click')
assert.equal(settle(), 6.8)
assert.equal(buttons.home.textContent, '6.8×')
scene.emit('click', { defaultPrevented: true })
assert.equal(settle(), 6.8, 'selecting a value preserves zoom')
scene.emit('click')
assert.equal(settle(), 24)
scene.emit('click')
assert.ok(settle() > 24)
buttons.home.onclick()
assert.equal(settle(), 1)
view.to(24)
assert.equal(settle(), 24, 'direct link bypasses the intermediate stop')

for (const expected of [12, 6.8, 3.4]) {
  buttons.out.onclick()
  assert.equal(settle(), expected)
}
buttons.home.onclick()
settle()
for (const expected of [2, 4, 6.8, 13.6]) {
  buttons.in.onclick()
  assert.equal(settle(), expected)
}

wheel(0, 300)
wheel(20, 200)
assert.equal(settle(), 6.8, 'wheel momentum cannot pass the stop')
wheel(30, -20)
assert.ok(settle() > 6.8, 'reversing direction releases the stop')
buttons.home.onclick()
settle()
wheel(500, -200, true)
wheel(530, -30, true)
assert.equal(settle(), 6.8, 'trackpad pinch remains at focus')
wheel(900, -30, true)
assert.ok(settle() > 6.8, 'a new pinch continues')

const touch = (type, width) =>
  scene.emit(type, { touches: [0, width].map((clientX) => ({ clientX, clientY: 0 })) })
view.to(4)
settle()
touch('touchstart', 100)
touch('touchmove', 200)
touch('touchmove', 240)
assert.equal(settle(), 6.8)
scene.emit('touchend')
touch('touchstart', 100)
touch('touchmove', 200)
assert.equal(settle(), 13.6)
scene.emit('touchend')
scene.emit('gesturestart')
scene.emit('gesturechange', { scale: 0.4 })
scene.emit('gesturechange', { scale: 0.3 })
assert.equal(settle(), 6.8)
scene.emit('gestureend')
scene.emit('gesturestart')
scene.emit('gesturechange', { scale: 0.5 })
assert.equal(settle(), 3.4)
scene.emit('gestureend')
view.to(6.8)
settle()
wheel(2000, -614)
wheel(2250, -190)
wheel(2600, -5)
assert.equal(settle(), 24, 'wheel momentum settles at 24× even with gaps')
wheel(3200, -100)
const deeper = settle()
assert.ok(deeper > 24 && deeper < 30, 'a deliberate follow-up scroll goes deeper gradually')
wheel(3350, 2000)
wheel(3600, 100)
assert.equal(settle(), 24, 'zooming back out stops on the complete layer')
wheel(4200, 2000)
assert.equal(settle(), 6.8)
wheel(4750, -900, true)
wheel(5000, -20, true)
assert.equal(settle(), 24, 'trackpad pinch holds at 24×')
wheel(5010, 20, true)
assert.ok(settle() < 24, 'intentional reversal releases the hold')
touch('touchstart', 100)
touch('touchmove', 160)
touch('touchmove', 220)
assert.equal(settle(), 24)
scene.emit('touchend')
touch('touchstart', 100)
touch('touchmove', 150)
assert.equal(settle(), 36)
scene.emit('touchend')
scene.emit('gesturestart')
scene.emit('gesturechange', { scale: 0.5 })
scene.emit('gesturechange', { scale: 0.3 })
assert.equal(settle(), 24)
scene.emit('gestureend')
buttons.out.onclick()
assert.equal(settle(), 12)
buttons.in.onclick()
assert.equal(settle(), 24)
buttons.in.onclick()
assert.equal(settle(), 48)
console.log('Verified focus stop, deeper zoom, buttons, links, wheel, touch and Safari gestures')

export const ink = '#283955'
export const paper = '#f5f6f5'
export const purple = '#474d7d',
  blue = '#38738b',
  green = '#486450',
  gold = '#ad7131'
// Use the same face, edge and grid for a collapsed matrix and its open stack.
export const weightTile = [purple, '#292f55', '#a6acce']
export const globalTile = ['#3a557c', '#1d3a5c', '#9fd0e3']
export const prefillTile = [blue, '#19465c', '#b3ddeb']
export const decodeTile = [green, '#273c32', '#acc9ab']

// Both scenes project their own coordinates. Keep face shading and mesh
// strokes consistent at all zoom levels, including the offline film.
export function tensorPainter(c) {
  function poly(points, fill, edge, width = 1, close = true) {
    let path = new Path2D()
    points.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)))
    if (close) path.closePath()
    if (fill) {
      c.fillStyle = fill
      c.fill(path)
    }
    if (edge) {
      c.strokeStyle = edge
      c.lineWidth = width
      c.stroke(path)
    }
    return path
  }
  function plate(pt, x, y, width, height, fill, edge, depth = 6, z = 0) {
    const a = pt(x, y, z),
      b = pt(x + width, y, z),
      d = pt(x, y + height, z),
      e = pt(x + width, y + height, z)
    if (depth) {
      const aa = pt(x, y, depth + z),
        bb = pt(x + width, y, depth + z),
        ee = pt(x + width, y + height, depth + z)
      poly([a, b, bb, aa], fill, edge, 0.65)
      poly([a, b, bb, aa], '#ffffff51')
      poly([b, bb, ee, e], edge)
    }
    return poly([a, b, e, d], fill, edge, 0.75)
  }
  function grid(nx, ny, width, height, stroke, lineWeight) {
    c.beginPath()
    for (let j = 1; j < nx; j++) {
      const x = (width * j) / nx
      c.moveTo(x, 0)
      c.lineTo(x, height)
    }
    for (let j = 1; j < ny; j++) {
      const y = (height * j) / ny
      c.moveTo(0, y)
      c.lineTo(width, y)
    }
    c.strokeStyle = stroke
    c.lineWidth = lineWeight
    c.stroke()
  }
  return { poly, plate, grid }
}

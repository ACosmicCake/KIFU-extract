// Go rules and the board drawing, shared by the Study and Review screens.
// Points are SGF coordinates ("qd"); a position is a Map from point to "B"/"W".

// Lines on the board now in use; every diagram brings its own.
let size = 19;
export const setSize = n => { size = n; };

const LETTERS = "ABCDEFGHJKLMNOPQRST";
const SVG = "http://www.w3.org/2000/svg";

export const other = c => (c === "B" ? "W" : "B");
export const colorName = c => (c === "B" ? "Black" : "White");
export const toXY = p => [p.charCodeAt(0) - 97, p.charCodeAt(1) - 97];
export const toPoint = (x, y) => String.fromCharCode(97 + x, 97 + y);
export const coord = p => (p ? LETTERS[p.charCodeAt(0) - 97] + (size - (p.charCodeAt(1) - 97)) : "pass");

function neighbours(p) {
  const [x, y] = toXY(p);
  return [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]
    .filter(([a, b]) => a >= 0 && a < size && b >= 0 && b < size).map(([a, b]) => toPoint(a, b));
}

function chain(board, p) {
  const color = board.get(p), stones = new Set([p]), todo = [p];
  let free = false;
  while (todo.length) {
    for (const q of neighbours(todo.pop())) {
      if (!board.has(q)) free = true;
      else if (board.get(q) === color && !stones.has(q)) { stones.add(q); todo.push(q); }
    }
  }
  return { stones, free };
}

// The position after a move, or null if it is not allowed. The book's own
// moves are played with force, whatever the scan made of the position.
export function play(board, color, p, { before = null, force = false } = {}) {
  if (!p) return new Map(board);
  if (board.has(p) && !force) return null;
  const next = new Map(board);
  next.set(p, color);
  for (const q of neighbours(p)) {
    if (next.get(q) === other(color)) {
      const { stones, free } = chain(next, q);
      if (!free) stones.forEach(s => next.delete(s));
    }
  }
  if (force) return next;
  if (!chain(next, p).free) return null;
  const same = before && before.size === next.size && [...next].every(([k, v]) => before.get(k) === v);
  return same ? null : next;
}

export function position(black, white) {
  return new Map([...black.map(p => [p, "B"]), ...white.map(p => [p, "W"])]);
}

function el(name, attrs = {}, text) {
  const node = document.createElementNS(SVG, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

const SHAPES = {
  triangle: (x, y) => `M${x} ${y - 0.27}l.25 .43h-.5z`,
  square: (x, y) => `M${x - 0.19} ${y - 0.19}h.38v.38h-.38z`,
  circle: (x, y) => `M${x - 0.21} ${y}a.21 .21 0 1 0 .42 0a.21 .21 0 1 0 -.42 0z`,
  cross: (x, y) => `M${x - 0.2} ${y - 0.2}l.4 .4m0 -.4l-.4 .4`,
};

export class Board {
  // onPoint(point) is called for clicks; ghost() gives the colour to preview.
  constructor({ onPoint, ghost = () => null, label = "Go board" }) {
    this.svg = el("svg", { class: "board", role: "img", "aria-label": label });
    const defs = el("defs");
    defs.innerHTML = `
      <radialGradient id="stoneB" cx="35%" cy="30%" r="75%"><stop offset="0" stop-color="#59625e"/><stop offset=".5" stop-color="#232b28"/><stop offset="1" stop-color="#0e1312"/></radialGradient>
      <radialGradient id="stoneW" cx="35%" cy="30%" r="80%"><stop offset="0" stop-color="#fff"/><stop offset=".7" stop-color="#f1f1ec"/><stop offset="1" stop-color="#cfd0c8"/></radialGradient>`;
    this.grid = el("g", { class: "grid" });
    this.area = el("g", { class: "area" });
    this.stones = el("g");
    this.over = el("g");
    this.preview = el("circle", { r: 0.47, class: "ghost", visibility: "hidden" });
    this.svg.append(defs, this.grid, this.area, this.stones, this.over, this.preview);

    const at = e => {
      const m = this.svg.getScreenCTM();
      if (!m) return null;
      const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
      const x = Math.round(q.x), y = Math.round(q.y);
      return x >= 0 && x < size && y >= 0 && y < size ? toPoint(x, y) : null;
    };
    if (onPoint) this.svg.addEventListener("click", e => { const p = at(e); if (p) onPoint(p); });
    this.svg.addEventListener("pointermove", e => {
      const p = at(e), color = p && e.pointerType === "mouse" && !this.position?.has(p) && ghost();
      if (!color) return this.preview.setAttribute("visibility", "hidden");
      const [cx, cy] = toXY(p);
      for (const [k, v] of Object.entries({ cx, cy, fill: `url(#stone${color})`, visibility: "visible" })) this.preview.setAttribute(k, v);
    });
    this.svg.addEventListener("pointerleave", () => this.preview.setAttribute("visibility", "hidden"));
  }

  drawGrid() {
    if (this.size === size) return;
    this.size = size;
    const end = size - 1, full = size + 1.7;
    this.svg.setAttribute("viewBox", `-1.35 -1.35 ${full} ${full}`);
    const base = [el("rect", { x: -1.35, y: -1.35, width: full, height: full, rx: 0.35, class: "wood" })];
    for (let i = 0; i < size; i++) {
      base.push(el("path", { d: `M0 ${i}H${end}M${i} 0V${end}`, class: i === 0 || i === end ? "edge" : "" }));
      base.push(el("text", { x: i, y: -0.82 }, LETTERS[i]), el("text", { x: i, y: end + 0.88 }, LETTERS[i]),
        el("text", { x: -0.88, y: i }, size - i), el("text", { x: end + 0.88, y: i }, size - i));
    }
    const stars = size === 19 ? [3, 9, 15] : size === 13 ? [3, 6, 9] : size % 2 ? [(size - 1) / 2] : [];
    for (const x of stars) for (const y of stars) base.push(el("circle", { cx: x, cy: y, r: 0.11 }));
    this.grid.replaceChildren(...base);
  }

  // numbers, labels: Map point -> text. marks: Map point -> shape. last: point.
  // hints: [{point, text, tone}]. ownership: a value per point, + for Black.
  show({ position, numbers = new Map(), labels = new Map(), marks = new Map(), last = null, hints = [], ownership = null }) {
    this.drawGrid();
    this.position = position;
    this.preview.setAttribute("visibility", "hidden");
    this.area.replaceChildren(...(ownership || []).flatMap((v, i) => {
      if (Math.abs(v) < 0.12) return [];
      const side = 0.24 + 0.36 * Math.abs(v);
      return [el("rect", { x: i % size - side / 2, y: Math.floor(i / size) - side / 2, width: side, height: side, class: v > 0 ? "ownB" : "ownW", opacity: Math.min(1, 0.25 + Math.abs(v) * 0.6) })];
    }));
    const stones = [];
    for (const [p, c] of position) {
      const [cx, cy] = toXY(p);
      stones.push(el("circle", { cx: cx + 0.04, cy: cy + 0.06, r: 0.48, class: "shadow" }),
        el("circle", { cx, cy, r: 0.48, fill: `url(#stone${c})`, class: `stone ${c}` }));
      // Under a stone the territory squares are hidden, so show doomed stones on top.
      const own = ownership ? ownership[cy * size + cx] * (c === "B" ? 1 : -1) : 1;
      if (own < 0) stones.push(el("rect", { x: cx + 0.14, y: cy + 0.14, width: 0.27, height: 0.27, stroke: c === "B" ? "none" : "#fff", "stroke-width": 0.03, class: c === "B" ? "ownW" : "ownB", opacity: Math.min(1, 0.4 - own) }));
    }
    this.stones.replaceChildren(...stones);

    const over = [];
    const ink = p => (position.get(p) === "B" ? "onB" : position.get(p) === "W" ? "onW" : "onBoard");
    for (const h of hints) {
      if (position.has(h.point)) continue;
      const [cx, cy] = toXY(h.point);
      over.push(el("circle", { cx, cy, r: 0.46, class: `hint ${h.tone}` }), el("text", { x: cx, y: cy, class: "hintText" }, h.text));
    }
    const written = new Set();
    for (const [p, text] of numbers) {
      if (!position.has(p)) continue;
      const [x, y] = toXY(p);
      written.add(p);
      over.push(el("text", { x, y, class: `num ${ink(p)} ${p === last ? "last" : ""} len${String(text).length}` }, text));
    }
    for (const [p, shape] of marks) {
      if (written.has(p)) continue;
      const [x, y] = toXY(p);
      if (!position.has(p)) over.push(el("circle", { cx: x, cy: y, r: 0.3, class: "wood" }));
      over.push(el("path", { d: SHAPES[shape](x, y), class: `mark ${ink(p)}` }));
      written.add(p);
    }
    for (const [p, text] of labels) {
      const [x, y] = toXY(p);
      if (written.has(p)) continue;
      if (position.has(p)) { over.push(el("text", { x, y, class: `num ${ink(p)}` }, text)); written.add(p); continue; }
      over.push(el("circle", { cx: x, cy: y, r: 0.36, class: "wood" }), el("text", { x, y, class: "letter" }, text));
    }
    if (last && position.has(last) && !written.has(last)) {
      const [cx, cy] = toXY(last);
      over.push(el("circle", { cx, cy, r: 0.17, class: `lastDot ${ink(last)}` }));
    }
    this.over.replaceChildren(...over);
  }
}

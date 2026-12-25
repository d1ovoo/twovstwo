/** The live inside of one player's network: what comes in, both hidden layers, and what it decides. Drawn from the real numbers. */

import { TEAM } from "./arena.js";
import { $ } from "./ui.js";

const INK = [42, 41, 37], ORANGE = [242, 106, 27], EMPTY = [231, 228, 220];
const KICKS = ["None", "Soft", "Hard", "Quick"];

const tone = (v) => {
  const t = Math.min(1, Math.abs(v)), to = v > 0 ? ORANGE : INK;
  return `rgb(${EMPTY.map((e, n) => Math.round(e + (to[n] - e) * t))})`;
};

/** The largest contributions from one layer to the next: activation times weight. */
function strongest(x, w, wide, count, only = wide) {
  const best = [];
  let floor = 0;
  for (let i = 0; i < x.length; i++) {
    if (Math.abs(x[i]) < 0.05) continue;
    for (let j = 0; j < only; j++) {
      const v = x[i] * w[i * wide + j], size = Math.abs(v);
      if (size <= floor) continue;
      best.push([size, i, j, v]);
      if (best.length > count * 4) { best.sort((a, b) => b[0] - a[0]); best.length = count; floor = best[count - 1][0]; }
    }
  }
  return best.sort((a, b) => b[0] - a[0]).slice(0, count);
}

export class Brain {
  constructor() {
    this.canvas = $("net");
    this.pen = this.canvas.getContext("2d");
    this.shown = null;
    this.visible = true;
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; }).observe(this.canvas);
    new ResizeObserver(() => this.resize()).observe(this.canvas.parentElement);
    const loop = () => { requestAnimationFrame(loop); if (this.visible && this.target && this.moving > 0) { this.moving--; this.draw(); } };
    loop();
  }

  resize() {
    const wide = this.canvas.parentElement.clientWidth, ratio = Math.min(3, devicePixelRatio || 1);
    if (!wide) return;
    const slim = wide < 560;
    const cell = Math.max(4, Math.min(10.5, wide / (slim ? 66 : 92)));
    this.box = { wide, cell, slim, high: Math.round(16 * cell + (slim ? 104 : 24)) };
    this.canvas.style.height = `${this.box.high}px`;
    this.canvas.width = wide * ratio; this.canvas.height = this.box.high * ratio;
    this.ratio = ratio;
    this.moving = 1;
  }

  show(k, thought, net) {
    this.k = k;
    if (!thought?.layers) { this.target = null; return; }
    const { layers, moves, kicks } = thought, first = !this.shown || this.net !== net;
    this.net = net;
    this.target = [...layers.slice(0, 3), Float32Array.from(moves), Float32Array.from({ length: 4 }, (_, n) => kicks[n] ?? 0)];
    if (first || !this.shown) this.shown = this.target.map((v) => Float32Array.from(v));
    this.choice = thought;
    if (this.visible) {
      const [a, b, c] = net.layers, wide = net.sizes[0][1];
      this.edges = [strongest(layers[0], a.w, wide, 34), strongest(layers[1], b.w, wide, 34), strongest(layers[2], c.w, net.sizes[2][1], 26, Math.min(13, net.sizes[2][1]))];
    }
    this.moving = 14;
  }

  draw() {
    const { pen, box } = this;
    if (!box || !this.target) return;
    const { cell: c, wide, slim } = box;
    this.shown.forEach((v, n) => { const to = this.target[n]; for (let i = 0; i < v.length; i++) v[i] += (to[i] - v[i]) * 0.3; });
    pen.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    pen.clearRect(0, 0, wide, box.high);
    const [inputs, one, two, moves, kicks] = this.shown, columns = one.length / 16, tall = 16 * c;
    // From left to right: 33 inputs, two hidden layers of 16 rows, the direction, the kick.
    const wideIn = 3 * c * 1.4, block = columns * c, round = Math.min(tall * 0.92, slim ? 84 : 150), bars = slim ? 0 : Math.max(120, wide * 0.17);
    const gap = (wide - wideIn - 2 * block - round - bars - (slim ? 0 : 26)) / 3;
    const at = [0, wideIn + gap, wideIn + block + 2 * gap, wideIn + 2 * block + 3 * gap], mid = tall / 2;
    const inCell = c * 1.4, top = mid - 5.5 * inCell;
    const spot = [
      (i) => [at[0] + ((i / 11) | 0) * inCell + inCell / 2, top + (i % 11) * inCell + inCell / 2],
      (i) => [at[1] + (i % columns) * c + c / 2, ((i / columns) | 0) * c + c / 2],
      (i) => [at[2] + (i % columns) * c + c / 2, ((i / columns) | 0) * c + c / 2],
      (i) => {
        if (i >= 9) return slim ? [at[3] + round / 2, mid] : [at[3] + round + 20, mid + (i - 10.5) * tall / 4.6];
        const a = -((i - 1) * Math.PI / 4 + (this.k > 1 ? Math.PI : 0));
        return i ? [at[3] + round / 2 + Math.cos(a) * round * 0.3, mid + Math.sin(a) * round * 0.3] : [at[3] + round / 2, mid];
      },
    ];
    this.edges?.forEach((list, layer) => {
      const most = list[0]?.[0] || 1;
      for (const [size, i, j, v] of list) {
        const [x1, y1] = spot[layer](i), [x2, y2] = spot[layer + 1](j), bend = (x2 - x1) * 0.45;
        pen.strokeStyle = v > 0 ? "#f26a1b" : "#2a2925"; pen.globalAlpha = 0.1 + 0.5 * size / most; pen.lineWidth = 0.6 + size / most;
        pen.beginPath(); pen.moveTo(x1, y1); pen.bezierCurveTo(x1 + bend, y1, x2 - bend, y2, x2, y2); pen.stroke();
      }
    });
    pen.globalAlpha = 1;
    const square = (x, y, size, v) => { pen.fillStyle = tone(v); pen.fillRect(x - size / 2 + 0.5, y - size / 2 + 0.5, size - 1, size - 1); };
    inputs.forEach((v, i) => square(...spot[0](i), inCell, v));
    one.forEach((v, i) => square(...spot[1](i), c, v));
    two.forEach((v, i) => square(...spot[2](i), c, v));

    // The direction it wants to run in, as it looks on the pitch.
    const cx = at[3] + round / 2, colour = TEAM[this.k >> 1];
    pen.beginPath(); pen.arc(cx, mid, round / 2 + 3, 0, 7); pen.fillStyle = "#f4f3ee"; pen.fill(); // lines to the kicks pass under the wheel
    for (let n = 1; n < 9; n++) {
      const a = -((n - 1) * Math.PI / 4 + (this.k > 1 ? Math.PI : 0)), wedge = (r, fill) => { pen.beginPath(); pen.moveTo(cx, mid); pen.arc(cx, mid, r, a - 0.365, a + 0.365); pen.fillStyle = fill; pen.fill(); };
      wedge(round / 2, "#e7e4dc");
      wedge(round * (0.11 + 0.39 * Math.sqrt(moves[n])), colour);
    }
    pen.beginPath(); pen.arc(cx, mid, round * 0.11, 0, 7); pen.fillStyle = moves[0] > 0.3 ? colour : "#f4f3ee"; pen.fill();

    pen.textBaseline = "middle";
    const font = (weight, size) => { pen.font = `${weight} ${size}px "Host Grotesk", sans-serif`; };
    const x0 = slim ? 46 : at[3] + round + 26, wideBar = slim ? wide - 100 : wide - x0 - 86;
    for (let n = 0; n < 4; n++) {
      const y = slim ? tall + 34 + n * 19 : mid + (n - 1.5) * tall / 4.6;
      font(n === this.choice.kick ? 600 : 400, 14); pen.fillStyle = "#171612"; pen.textAlign = "left"; pen.fillText(KICKS[n], slim ? 0 : x0, y);
      const from = slim ? x0 : x0 + 44;
      pen.fillStyle = "#e7e4dc"; pen.fillRect(from, y - 4, wideBar, 8);
      pen.fillStyle = colour; pen.fillRect(from, y - 4, wideBar * kicks[n], 8);
      pen.textAlign = "right"; pen.fillStyle = "#171612"; pen.fillText(`${Math.round(100 * kicks[n])}%`, wide, y);
    }
    font(400, slim ? 12 : 13.5); pen.fillStyle = "#5f5c54";
    const labels = slim ? [[at[0], "33", "left"], [at[1] + block / 2, String(one.length), "center"], [at[2] + block / 2, String(two.length), "center"], [cx, "Run", "center"]]
      : [[at[0], `${inputs.length} inputs`, "left"], [at[1] + block / 2, `${one.length} neurons`, "center"], [at[2] + block / 2, `${two.length} neurons`, "center"], [cx, "Run", "center"], [x0, "Kick", "left"]];
    for (const [x, text, align] of labels) { pen.textAlign = align; pen.fillText(text, x, tall + 15); }
  }
}

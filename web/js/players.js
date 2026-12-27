/** Who can play: trained networks and a scripted bot. The same as football/players.py, for one player at a time. */

import { CLASSIC, LENGTH, OBS, QUICK, SEES, WIDTH } from "./game.js";

const MOVES = 9, KICKS = 3;
const AIM_NEAR = 1.5; // metres; with the ball further away a kick does nothing, so they just run

/** 16-bit numbers, as the weights are stored, to 32-bit ones. */
function widen(half) {
  const out = new Float32Array(half.length);
  for (let n = 0; n < half.length; n++) {
    const h = half[n], sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 31, frac = h & 1023;
    out[n] = sign * (exp ? 2 ** (exp - 15) * (1 + frac / 1024) : 2 ** -14 * (frac / 1024));
  }
  return out;
}

const softmax = (logits, chance) => {
  const top = Math.max(...logits), raw = Array.from(logits, (v) => Math.exp((v - top) / chance)), all = raw.reduce((a, b) => a + b, 0);
  return raw.map((v) => v / all);
};
const draw = (odds, chance) => {
  let left = chance();
  for (let n = 0; n < odds.length; n++) if ((left -= odds[n]) < 0) return n;
  return odds.indexOf(Math.max(...odds));
};
const length = (x, y) => Math.hypot(x, y);

/** Ball and player both still, exactly as far apart as at a restart. */
const taking = (o) => length(o[8], o[9]) < 1e-3 && length(o[4], o[5]) < 1e-3 && Math.abs(o[12] * 3 - 0.75) < 0.02;

export class Net {
  /** `chance` below 1 makes them pick their favourite actions more often than in training. */
  constructor(buffer, [sees, width, outputs], chance) {
    const all = widen(new Uint16Array(buffer));
    this.sizes = [[sees, width], [width, width], [width, outputs]];
    this.chance = chance;
    this.layers = [];
    let at = 0;
    for (const [a, b] of this.sizes) {
      this.layers.push({ w: all.subarray(at, at + a * b), b: all.subarray(at + a * b, at + a * b + b) });
      at += a * b + b;
    }
    if (at !== all.length) throw new Error("The network file does not have the expected size.");
  }

  /** All activations: what goes in, both hidden layers, and the outputs. */
  run(seen) {
    const found = [Float32Array.from({ length: this.sizes[0][0] }, (_, n) => seen[n] ?? 0)];
    this.layers.forEach(({ w, b }, n) => {
      const x = found[n], y = Float32Array.from(b), wide = y.length;
      for (let i = 0; i < x.length; i++) {
        const v = x[i];
        if (v !== 0) for (let j = 0, at = i * wide; j < wide; j++) y[j] += v * w[at + j];
      }
      if (n < 2) for (let j = 0; j < wide; j++) y[j] = Math.tanh(y[j]);
      found.push(y);
    });
    return found;
  }

  /** Draws a move and a kick. `mind` is what the page shows of the decision. */
  act(seen, chance) {
    const layers = this.run(seen), out = layers[3], less = taking(seen) ? 1 : this.chance;
    const kicks = softmax(out.subarray(MOVES, Math.min(out.length, MOVES + KICKS + 1)), less), kick = draw(kicks, chance);
    let ways = out.subarray(0, MOVES);
    if (out.length > MOVES + KICKS + 1) { // a direction of its own for kicking and for the quick move
      const part = kick === QUICK && seen[OBS] < 1e-4 ? 2 : kick > 0 && kick < QUICK && seen[12] < AIM_NEAR / 3 ? 1 : 0;
      if (part) ways = out.subarray(MOVES + KICKS + 1 + (part - 1) * MOVES, MOVES + KICKS + 1 + part * MOVES);
    }
    const moves = softmax(ways, less), move = draw(moves, chance);
    return { move, kick, mind: { layers, moves, kicks } };
  }
}

/** The move to press during a kick so that it goes as nearly as possible towards the target. Same rule as `kickWay`. */
function steer(line, target) {
  let best = 0, most = -Infinity;
  for (let m = 0; m < MOVES; m++) {
    const a = (m - 1) * Math.PI / 4;
    let x = line[0] + (m ? CLASSIC.aim * Math.cos(a) : 0), y = line[1] + (m ? CLASSIC.aim * Math.sin(a) : 0);
    const back = Math.min(0, x * line[0] + y * line[1]);
    x -= line[0] * back; y -= line[1] * back;
    const size = length(x, y), fit = size < 1e-3 ? line[0] * target[0] + line[1] * target[1] : (x * target[0] + y * target[1]) / size;
    if (fit > most) { most = fit; best = m; }
  }
  return best;
}

/** Simple scripted player: the nearest one attacks the ball and shoots, the other covers the goal. */
export class Bot {
  act(o) {
    const unit = (x, y) => { const s = Math.max(length(x, y), 1e-12); return [x / s, y / s]; };
    const me = [o[0] * LENGTH, o[1] * WIDTH], ball = [o[2] * LENGTH, o[3] * WIDTH], rolling = [o[8] * 9, o[9] * 9];
    const mate = [me[0] + o[17] * 10, me[1] + o[18] * 10];
    const soon = [ball[0] + rolling[0] * 0.25, ball[1] + rolling[1] * 0.25], way = unit(LENGTH - soon[0], -soon[1]);
    const from = [me[0] - soon[0], me[1] - soon[1]], ahead = from[0] * way[0] + from[1] * way[1] > -0.2;
    const across = [-way[1], way[0]], off = from[0] * across[0] + from[1] * across[1], s = off >= 0 ? 1 : -1;
    let target = [soon[0] - way[0] * 0.75, soon[1] - way[1] * 0.75];
    if (ahead) target = [soon[0] - way[0] * 0.6 + across[0] * s * 1.3, soon[1] - way[1] * 0.6 + across[1] * s * 1.3];
    if (Math.abs(off) < 0.35 && !ahead) target = [soon[0] + way[0] * 2, soon[1] + way[1] * 2];
    if (length(me[0] - ball[0], me[1] - ball[1]) > length(mate[0] - ball[0], mate[1] - ball[1])) {
      target = [ball[0] + (-LENGTH - ball[0]) * 0.45, ball[1] - ball[1] * 0.45];
    }
    const sx = target[0] - me[0], sy = target[1] - me[1];
    let move = length(sx, sy) < 0.15 ? 0 : ((Math.round(Math.atan2(sy, sx) / (Math.PI / 4)) + 8) % 8) + 1;
    const dx = ball[0] - me[0], dy = ball[1] - me[1], gap = length(dx, dy), line = unit(dx, dy), goal = unit(LENGTH - ball[0], -ball[1]);
    const linedUp = line[0] * goal[0] + line[1] * goal[1], opponent = [me[0] + o[21] * 10, me[1] + o[22] * 10];
    const shoot = linedUp > 0.97 && length(LENGTH - ball[0], ball[1]) < 11;
    const clear = length(opponent[0] - ball[0], opponent[1] - ball[1]) < 1.6 && linedUp > 0.5;
    let kick = gap <= CLASSIC.reach + 0.1 && (shoot || clear) ? 2 : 0;
    if (kick) move = steer(line, goal);
    if (length(...rolling) < 1e-3 && length(o[4], o[5]) < 1e-3 && Math.abs(gap - 0.75) < 0.02) { // a restart: pass to the teammate
      const to = [mate[0] - ball[0], mate[1] - ball[1]];
      move = steer(line, unit(...to));
      kick = length(...to) > 10 ? 2 : 1;
    }
    return { move, kick, mind: null };
  }
}

const loaded = new Map();
/** An AI from data/site.json, loaded when it is first needed. Most were trained twice: one plays for orange and the other for black, so nobody meets an exact copy. */
export function load(ai, side) {
  const file = ai.nets.at(side ? -1 : 0);
  if (!file) return new Bot();
  if (!loaded.has(file.file)) {
    const net = fetch(`data/nets/${file.file}`).then((r) => { if (!r.ok) throw new Error(`${ai.name} could not be loaded.`); return r.arrayBuffer(); }).then((b) => new Net(b, file.shape, ai.chance));
    net.catch(() => loaded.delete(file.file));
    loaded.set(file.file, net);
  }
  return loaded.get(file.file);
}

export { SEES };

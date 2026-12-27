const R2 = Math.SQRT1_2;
const DIRS = [
  [0, 0], [1, 0], [R2, R2], [0, 1], [-R2, R2],
  [-1, 0], [-R2, -R2], [0, -1], [R2, -R2]
];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const GOAL = { x: 15, y: 0 };
const OWN = { x: -15, y: 0 };

// How good it is for us / bad for us when a side has the ball at p
const ourValue = (p) => 0.1 + 0.5 * Math.exp(-dist(p, GOAL) / 7);
const foeValue = (p) => -(0.1 + 0.5 * Math.exp(-dist(p, OWN) / 7));

function ballAt(b, t) {
  const k = (1 - Math.exp(-0.6 * t)) / 0.6;
  return { x: b.x + b.vx * k, y: b.y + b.vy * k };
}

// Distance from q to the area player p can cover in time t (<= 0: reachable)
function gap(p, q, t, radius, delay) {
  const k = (1 - Math.exp(-3 * t)) / 3;
  const u = Math.max(0, t - delay);
  const run = 6 * (u - (1 - Math.exp(-3 * u)) / 3);
  return Math.hypot(p.x + p.vx * k - q.x, p.y + p.vy * k - q.y) - radius - run;
}

function intercept(p, b) {
  let last = { x: b.x, y: b.y };
  for (let t = 0; t <= 5; t += 0.05) {
    const q = ballAt(b, t);
    if (Math.abs(q.x) > 15.1 || Math.abs(q.y) > 10.1) {
      return { t: t + 1 + dist(p, last) / 6, p: last };
    }
    last = q;
    if (gap(p, q, t, 0.7, 0) <= 0) return { t: t, p: q };
  }
  return { t: 5 + dist(p, last) / 6, p: last };
}

function steer(me, target, stop) {
  const ex = target.x - me.x - me.vx * 0.28;
  const ey = target.y - me.y - me.vy * 0.28;
  if (Math.hypot(ex, ey) < stop) return 0;
  return dirTo(ex, ey);
}

function dirTo(x, y) {
  let best = 1, bs = -Infinity;
  for (let i = 1; i < 9; i++) {
    const d = DIRS[i][0] * x + DIRS[i][1] * y;
    if (d > bs) { bs = d; best = i; }
  }
  return best;
}

function kickDir(me, ball, m) {
  let ux = ball.x - me.x, uy = ball.y - me.y;
  const l = Math.hypot(ux, uy);
  if (l < 1e-4) { ux = 1; uy = 0; } else { ux /= l; uy /= l; }
  const x = ux + 1.5 * DIRS[m][0], y = uy + 1.5 * DIRS[m][1];
  const n = Math.hypot(x, y);
  if (n < 1e-4) return null;
  if ((x * ux + y * uy) / n < 0.02) return null;
  return [x / n, y / n];
}

function scoreKick(s, dir, speed, restart, noGoal) {
  const me = s.me;
  const b = {
    x: s.ball.x, y: s.ball.y,
    vx: dir[0] * speed + 0.3 * me.vx,
    vy: dir[1] * speed + 0.3 * me.vy
  };
  let tUs = Infinity, tFoe = Infinity, pUs = null, pFoe = null;
  let margin = 3, out = null, prev = { x: b.x, y: b.y };
  for (let t = 0.05; t <= 3; t += 0.05) {
    const q = ballAt(b, t);
    if (Math.abs(q.x) > 15 || Math.abs(q.y) > 10) {
      out = q;
      if (Math.abs(q.x) > 15) {
        const edge = q.x > 0 ? 15 : -15;
        const f = (edge - prev.x) / ((q.x - prev.x) || 1e-6);
        out = { x: q.x, y: prev.y + (q.y - prev.y) * f };
      }
      break;
    }
    prev = q;
    const sp = Math.hypot(b.vx, b.vy) * Math.exp(-0.6 * t);
    for (const f of s.foes) {
      const g = gap(f, q, t, 0.7, 0.1);
      if (g < margin) margin = g;
      if (g <= 0 && t < tFoe) { tFoe = t; pFoe = q; }
    }
    if (tUs === Infinity) {
      if (sp < 11.5 && gap(s.mate, q, t, 0.6, 0.15) <= 0) { tUs = t; pUs = q; }
      else if (!restart && t > 0.6 && gap(me, q, t, 0.5, 0.1) <= 0) { tUs = t; pUs = q; }
    }
  }
  if (out && out.x < -15 && Math.abs(out.y) < 3.4 && tUs === Infinity) return -1;
  if (out && out.x > 15 && Math.abs(out.y) < 2.75 && !noGoal) {
    const p = clamp(0.5 + margin * 0.7, 0.03, 0.96);
    return p - (1 - p) * 0.12;
  }
  let outVal = -0.12;
  if (out) {
    if (out.x < -15) outVal = -0.35;
    else if (out.x <= 15) outVal = foeValue(out) - 0.01;
  }
  if (tUs === Infinity && tFoe === Infinity) return out ? outVal : -0.03;
  if (tUs === Infinity) return Math.min(foeValue(pFoe), out ? outVal : 0);
  const p = tFoe === Infinity ? 0.95 : clamp(0.5 + (tFoe - tUs) * 1.3, 0.03, 0.95);
  return p * ourValue(pUs) + (1 - p) * foeValue(pFoe || pUs);
}

function bestKick(s, restart, noGoal) {
  let best = { v: -Infinity, move: 1, kick: 2 };
  for (let m = 0; m < 9; m++) {
    const d = kickDir(s.me, s.ball, m);
    if (!d) continue;
    for (let k = 1; k <= 2; k++) {
      const v = scoreKick(s, d, k === 1 ? 13 : 18, restart, noGoal);
      if (v > best.v) best = { v: v, move: m, kick: k };
    }
  }
  return best;
}

function dribble(s, step) {
  const me = s.me;
  let best = 1, bs = -Infinity;
  for (let i = 1; i < 9; i++) {
    const p = {
      x: me.x + me.vx * 0.15 + DIRS[i][0] * step,
      y: me.y + me.vy * 0.15 + DIRS[i][1] * step
    };
    let v = -Math.hypot(p.x - 15.5, p.y);
    for (const f of s.foes) {
      const q = { x: f.x + f.vx * 0.25, y: f.y + f.vy * 0.25 };
      v -= Math.max(0, 2.6 - dist(p, q)) * 1.6;
    }
    v -= Math.max(0, Math.abs(p.y) - 8.7) * 3;
    v -= Math.max(0, -13.5 - p.x) * 3;
    if (p.x > 14 && Math.abs(p.y) > 2.5) v -= (p.x - 14) * 3;
    if (v > bs) { bs = v; best = i; }
  }
  return best;
}

function segDist(p, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y;
  const l = dx * dx + dy * dy || 1e-6;
  const t = clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / l, 0, 1);
  return Math.hypot(a.x + dx * t - p.x, a.y + dy * t - p.y);
}

function supportSpot(s) {
  const b = s.ball, me = s.me;
  let best = { x: me.x, y: me.y }, bs = -Infinity;
  for (let dx = -4; dx <= 10; dx += 2) {
    const x = clamp(b.x + dx, -12, 12.5);
    for (let y = -8; y <= 8; y += 2) {
      const p = { x: x, y: y };
      let lane = 2.5, space = 4;
      for (const f of s.foes) {
        lane = Math.min(lane, segDist(f, b, p));
        space = Math.min(space, dist(f, p));
      }
      const v = ourValue(p) + lane * 0.1 + space * 0.04 -
        Math.abs(dist(b, p) - 7) * 0.02 - dist(me, p) * 0.015;
      if (v > bs) { bs = v; best = p; }
    }
  }
  return best;
}

function keeperSpot(s) {
  const b = s.ball;
  const other = s.foes[1] || s.foes[0];
  const ax = b.x * 0.85 + other.x * 0.15;
  const ay = b.y * 0.85 + other.y * 0.15;
  const dx = ax + 15, dy = ay;
  const d = Math.hypot(dx, dy) || 1;
  const o = Math.min(clamp(d * 0.3, 1, 5), d);
  return { x: -15 + dx / d * o, y: dy / d * o };
}

function isTaker(p, b) {
  return Math.hypot(b.vx, b.vy) < 0.05 && Math.hypot(p.vx, p.vy) < 0.05 &&
    Math.abs(dist(p, b) - 0.75) < 0.04;
}

function think(s, mem) {
  const me = s.me, mate = s.mate, b = s.ball, foes = s.foes;
  mem.tick = (mem.tick || 0) + 1;
  const tick = mem.tick;
  if (mem.lastKick === undefined) mem.lastKick = -99;

  const dMe = dist(me, b), dMate = dist(mate, b);
  const dFoe = Math.min(dist(foes[0], b), dist(foes[1], b));
  const atCentre = Math.hypot(b.x, b.y) < 0.05;

  // Restarts
  const myRestart = !atCentre && dFoe > 4.5 && isTaker(me, b);
  const mateRestart = !atCentre && !myRestart && dFoe > 4.5 && isTaker(mate, b);
  const foeRestart = !atCentre && dMe > 4.5 && dMate > 4.5 &&
    (isTaker(foes[0], b) || isTaker(foes[1], b));

  if (myRestart) {
    mem.wait = (mem.wait || 0) + 1;
    mem.noTouch = "me";
    mem.noTouchTick = tick;
    const side = Math.abs(b.y) > 9 && Math.abs(b.x) < 14;
    const k = bestKick(s, true, side);
    const need = mem.wait < 8 ? 0.3 : mem.wait < 20 ? 0.12 : -9;
    if (mem.wait > 2 && k.v > need) {
      mem.lastKick = tick;
      return { move: k.move, kick: k.kick };
    }
    return { move: 0, kick: 0 };
  }
  mem.wait = 0;
  if (mateRestart) {
    mem.noTouch = "mate";
    mem.noTouchTick = tick;
    return { move: steer(me, supportSpot(s), 0.4), kick: 0 };
  }
  if (mem.noTouch) {
    const otherD = mem.noTouch === "me" ? dMate : dMe;
    if (otherD < 0.9 || dFoe < 0.9 || atCentre || tick - mem.noTouchTick > 40) {
      mem.noTouch = null;
    }
  }

  if (foeRestart) {
    const taker = isTaker(foes[0], b) ? foes[0] : foes[1];
    const other = taker === foes[0] ? foes[1] : foes[0];
    const dm = dist(me, other), dt = dist(mate, other);
    if (dm < dt || (dm === dt && me.y > mate.y)) {
      const d = dist(other, b) || 1;
      const mark = {
        x: other.x + (b.x - other.x) / d * 1.2 - 0.3,
        y: other.y + (b.y - other.y) / d * 1.2
      };
      return { move: steer(me, mark, 0.3), kick: 0 };
    }
    return { move: steer(me, keeperSpot(s), 0.3), kick: 0 };
  }

  const ready = tick - mem.lastKick >= 5;
  const banned = mem.noTouch === "me";

  // On the ball
  if (dMe < 0.9 && !banned && (dMe <= dMate || dMate > 0.9)) {
    if (dFoe < 0.9 && dFoe < dMe) {
      // Opponent is nearer: poke the ball loose, else fight for it
      if (ready) {
        let bm = 1, bs = -Infinity;
        for (let m = 0; m < 9; m++) {
          const d = kickDir(me, b, m);
          if (!d) continue;
          const q = { x: b.x + d[0] * 1.5, y: b.y + d[1] * 1.5 };
          const v = d[0] + 0.5 * Math.min(dist(q, foes[0]), dist(q, foes[1])) -
            0.3 * dist(q, me);
          if (v > bs) { bs = v; bm = m; }
        }
        mem.lastKick = tick;
        return { move: bm, kick: 1 };
      }
      return { move: steer(me, { x: b.x - 0.1, y: b.y }, 0.05), kick: 0 };
    }
    const keep = ourValue(b) + 0.04 - 0.14 * Math.max(0, 2.5 - dFoe);
    if (ready) {
      const k = bestKick(s, false, false);
      if (k.v > keep + 0.03) {
        mem.lastKick = tick;
        return { move: k.move, kick: k.kick };
      }
    }
    if (dFoe < 1.6 && me.wait <= 0) {
      mem.lastKick = tick; // no kicking for 0.5 s after a quick move
      return { move: dribble(s, 2.2), kick: 3 };
    }
    return { move: dribble(s, 1.4), kick: 0 };
  }

  // Save a shot that is heading into our goal
  if (b.vx < -5 && !banned) {
    const yCross = b.y + b.vy / b.vx * (-15 - b.x);
    const reaches = -b.vx / 0.6 > b.x + 15;
    if (reaches && Math.abs(yCross) < 3.4 && me.x < b.x) {
      const goalLine = { x: -15, y: yCross };
      const dx = goalLine.x - b.x, dy = goalLine.y - b.y;
      const l = dx * dx + dy * dy || 1e-6;
      const f = clamp(((me.x - b.x) * dx + (me.y - b.y) * dy) / l, 0, 1);
      const q = { x: b.x + dx * f, y: b.y + dy * f };
      const off = dist(me, q);
      if (off < 4) {
        const m = off < 0.15 ? 0 : dirTo(q.x - me.x, q.y - me.y);
        const along = m ? me.vx * DIRS[m][0] + me.vy * DIRS[m][1] : 0;
        if (off > 0.9 && me.wait <= 0 && along < 4) {
          mem.lastKick = tick;
          return { move: m, kick: 3 };
        }
        return { move: m, kick: 0 };
      }
    }
  }

  // Who goes to the ball?
  const mine = intercept(me, b), his = intercept(mate, b);
  const foeT = Math.min(intercept(foes[0], b).t, intercept(foes[1], b).t);
  let a = mine.t + dMe * 0.02, c = his.t + dMate * 0.02;
  if (mem.chaser === "me") a -= 0.12;
  if (mem.chaser === "mate") c -= 0.12;
  if (mem.noTouch === "me") a += 99;
  if (mem.noTouch === "mate") c += 99;
  const iChase = a < c || (a === c && me.y > mate.y);
  mem.chaser = iChase ? "me" : "mate";

  const mateHas = dMate < 0.95 && dMate <= dFoe;
  const foeHas = dFoe < 0.95 && dFoe < dMate && dFoe < dMe;

  if (mateHas) return { move: steer(me, supportSpot(s), 0.4), kick: 0 };

  if (iChase) {
    const t = { x: mine.p.x, y: mine.p.y };
    if (foeHas) {
      // Close down from the goal side
      const d = dist(t, OWN) || 1;
      const g = Math.min(0.4, dMe * 0.2);
      t.x += (OWN.x - t.x) / d * g;
      t.y += (OWN.y - t.y) / d * g;
    }
    const m = steer(me, t, 0.05);
    const along = me.vx * DIRS[m][0] + me.vy * DIRS[m][1];
    const far = dist(me, t);
    if (!foeHas && m && me.wait <= 0 && along < 3 && far > 1.5 && far < 6 &&
        Math.abs(foeT - mine.t) < 0.35) {
      mem.lastKick = tick;
      return { move: m, kick: 3 };
    }
    return { move: m, kick: 0 };
  }

  if (!foeHas && his.t < foeT - 0.2 && mem.noTouch !== "mate") {
    return { move: steer(me, supportSpot(s), 0.4), kick: 0 };
  }
  return { move: steer(me, keeperSpot(s), 0.25), kick: 0 };
}

export default function play(s, memory) {
  try {
    const r = think(s, memory);
    return { move: r.move | 0, kick: r.kick | 0 };
  } catch (e) {
    return { move: dirTo(s.ball.x - s.me.x, s.ball.y - s.me.y), kick: 0 };
  }
}

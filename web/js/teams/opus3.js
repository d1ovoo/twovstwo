const R = Math.SQRT1_2;
const D = [[0, 0], [1, 0], [R, R], [0, 1], [-R, R], [-1, 0], [-R, -R], [0, -1], [R, -R]];
const hyp = (a, b) => Math.sqrt(a * a + b * b);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// How good it is to have the ball at this place (attacking right)
function val(x, y) {
  return Math.min(0.65, Math.exp(-hyp(15 - x, y * 1.3) / 10));
}
// How bad it is if the opponents have it there
function loss(x, y) {
  return val(-x, y);
}
// Signed gap between a point and what a player can reach in time t
function gap(p, x, y, t, r) {
  if (t < 0) t = 0;
  const c = (1 - Math.exp(-3 * t)) / 3;
  return hyp(x - p.x - p.vx * c, y - p.y - p.vy * c) - 6 * (t - c) - r;
}
function dirTo(dx, dy) {
  let best = 0, bv = -Infinity;
  if (hyp(dx, dy) < 1e-6) return 0;
  for (let i = 1; i < 9; i++) {
    const v = dx * D[i][0] + dy * D[i][1];
    if (v > bv) { bv = v; best = i; }
  }
  return best;
}
function moveTo(p, x, y) {
  const dx = x - p.x - p.vx / 3, dy = y - p.y - p.vy / 3;
  if (hyp(dx, dy) < 0.25) return 0;
  return dirTo(dx, dy);
}
// Earliest meeting with the rolling ball, or the closest chance
function intercept(p, b) {
  let best = null;
  for (let t = 0; t <= 4; t += 0.05) {
    const k = (1 - Math.exp(-0.6 * t)) / 0.6;
    const x = b.x + b.vx * k, y = b.y + b.vy * k;
    if (t > 0 && (Math.abs(x) > 15 || Math.abs(y) > 10)) break;
    const g = gap(p, x, y, t, 0.6);
    if (!best || g < best.g) best = { t: t, x: x, y: y, g: g };
    if (g <= 0) return { t: t, x: x, y: y, g: 0 };
  }
  best.t = 4 + best.g;
  return best;
}
// Expected value of a ball released with this velocity
function evalBall(s, vx, vy, meOk, mateOk, noGoal) {
  const b = s.ball;
  let minM = 9, lx = b.x, ly = b.y, best = -Infinity;
  let px = b.x, py = b.y;
  const mix = (v) => {
    const q = 1 / (1 + Math.exp(-3 * (minM - 0.1)));
    return q * v - (1 - q) * loss(lx, ly);
  };
  for (let t = 0.05; t <= 3; t += 0.05) {
    const e = Math.exp(-0.6 * t), k = (1 - e) / 0.6;
    const x = b.x + vx * k, y = b.y + vy * k;
    if (Math.abs(x) > 15) {
      const gx = x > 0 ? 15 : -15;
      const f = (gx - px) / ((x - px) || 1e-9);
      const gy = py + (y - py) * f;
      if (x < 0 && Math.abs(gy) < 3.2) return -1;
      if (x > 0 && Math.abs(gy) < 2.8 && !noGoal) return Math.max(best, mix(1));
      return Math.max(best, mix(-0.7 * loss(gx, gy)));
    }
    if (Math.abs(y) > 10) return Math.max(best, mix(-0.7 * loss(x, y)));
    for (const f of s.foes) {
      const extra = f.wait <= 0 ? Math.min(0.3, t) : 0;
      const m = gap(f, x, y, t - 0.1, 0.7) - extra;
      if (m < minM) { minM = m; lx = x; ly = y; }
    }
    const sp = hyp(vx, vy) * e;
    const c = sp > 10 ? 0.85 : 1;
    if (mateOk && gap(s.mate, x, y, t - 0.15, 0.6) <= 0) best = Math.max(best, mix(val(x, y) * c));
    if (meOk && t > 0.5 && gap(s.me, x, y, t - 0.1, 0.5) <= 0) best = Math.max(best, mix(val(x, y) * c * 0.9));
    px = x; py = y;
  }
  return best > -Infinity ? best : mix(-0.5 * loss(px, py));
}
function bestKick(s, powers, meOk, mateOk, noGoal) {
  const me = s.me, b = s.ball;
  let ux = b.x - me.x, uy = b.y - me.y;
  const l = hyp(ux, uy) || 1e-6;
  ux /= l; uy /= l;
  let best = { v: -Infinity, move: 0, kick: 1 };
  for (let i = 0; i < 9; i++) {
    let x = ux + 1.5 * D[i][0], y = uy + 1.5 * D[i][1];
    const n = hyp(x, y);
    if (n < 0.05) continue;
    x /= n; y /= n;
    if (x * ux + y * uy < 0.02) continue;
    for (const p of powers) {
      const v = evalBall(s, x * p[1] + 0.3 * me.vx, y * p[1] + 0.3 * me.vy, meOk, mateOk, noGoal);
      if (v > best.v) best = { v: v, move: i, kick: p[0] };
    }
  }
  return best;
}
const POWERS = [[1, 13], [2, 18]];

export default function play(s, memory) {
  const m = memory, me = s.me, mate = s.mate, b = s.ball, foes = s.foes;
  if (m.t === undefined) { m.t = 0; m.ready = 0; m.taker = 0; m.takerT = 0; m.rs = 0; }
  m.t += 0.1;

  const dist = (p) => hyp(p.x - b.x, p.y - b.y);
  const dMe = dist(me), dMate = dist(mate);
  const dF = Math.min(dist(foes[0]), dist(foes[1]));
  const bs = hyp(b.vx, b.vy);
  const isTaker = (p) => bs < 0.03 && hyp(p.vx, p.vy) < 0.03 && Math.abs(dist(p) - 0.75) < 0.03;

  // Restarts: remember who took it, since the taker may not touch it twice
  const myRestart = isTaker(me) && dF > 4;
  const mateRestart = !myRestart && isTaker(mate) && dF > 4;
  const foeRestart = !myRestart && !mateRestart && dMe > 4 && dMate > 4 &&
    (isTaker(foes[0]) || isTaker(foes[1]));
  if (myRestart) { m.taker = 1; m.takerT = m.t; }
  else if (mateRestart) { m.taker = 2; m.takerT = m.t; }
  else if (m.taker) {
    const other = m.taker === 1 ? dMate : dMe;
    if (other < 0.9 || dF < 0.9 || m.t - m.takerT > 4) m.taker = 0;
  }
  const meOk = m.taker !== 1, mateOk = m.taker !== 2;

  if (myRestart) {
    m.rs += 0.1;
    const k = bestKick(s, POWERS, false, true, Math.abs(b.y) > 9.5 && Math.abs(b.x) < 14);
    if (m.rs > 0.4 && (k.v > 0.35 - 0.15 * m.rs || m.rs > 2.7)) {
      m.ready = m.t + 0.5;
      return { move: k.move, kick: k.kick };
    }
    return { move: 0, kick: 0 };
  }
  m.rs = 0;

  const canKick = m.t >= m.ready - 0.01;
  const act = (move, kick) => {
    if (kick) m.ready = m.t + 0.5;
    return { move: move, kick: kick };
  };

  // Who goes to the ball?
  const iMe = intercept(me, b), iMate = intercept(mate, b);
  const foeT = Math.min(intercept(foes[0], b).t, intercept(foes[1], b).t);
  const foeHas = dF < 0.95 && dF < dMe && dF < dMate;
  const cost = (p, it, d, ok) =>
    it.t + 0.02 * d + (ok ? 0 : 50) + (foeHas && p.x > b.x + 0.5 ? 0.3 : 0);
  const cMe = cost(me, iMe, dMe, meOk), cMate = cost(mate, iMate, dMate, mateOk);
  let chaser = cMe < cMate || (cMe === cMate && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));
  if (meOk && dMe < 0.9 && dMe < dMate) chaser = true;
  else if (mateOk && dMate < 0.9 && dMate < dMe) chaser = false;
  if (mateRestart) chaser = false;

  // Is the ball rolling into our goal?
  let danger = false;
  if (b.vx < -3) {
    const k = (-15 - b.x) / b.vx;
    if (k < 1 / 0.6 && Math.abs(b.y + b.vy * k) < 3.4) danger = true;
  }

  // On the ball
  if (meOk && dMe < 0.89 && (dMe <= dMate || dMate > 0.9 || danger)) {
    const foeNearer = dF < 0.9 && dF < dMe;
    if (foeNearer) {
      if (canKick) {
        const k = bestKick(s, [[1, 3]], true, mateOk, false);
        if (k.v > -0.95) return act(k.move, 1);
      }
      return { move: moveTo(me, b.x + b.vx * 0.15 - 0.2, b.y + b.vy * 0.15), kick: 0 };
    }
    const f = clamp((dF - 0.8) / 2.5, 0.15, 1);
    let hold = f * val(Math.min(14, b.x + 1.5), b.y * 0.9) - (1 - f) * loss(b.x, b.y);
    if (bs > 6.5) hold = evalBall(s, b.vx, b.vy, true, mateOk, false);
    const k = bestKick(s, POWERS, true, mateOk, false);
    if (canKick && k.v > hold + 0.02) return act(k.move, k.kick);

    // Dribble
    let bm = 1, bv = -Infinity, open = 0;
    for (let i = 1; i < 9; i++) {
      const x = b.x + D[i][0] * 2, y = b.y + D[i][1] * 2;
      let v = -hyp(15 - x, y) / 10, near = 99;
      for (const o of foes) {
        const d = hyp(x - o.x - o.vx * 0.25, y - o.y - o.vy * 0.25);
        near = Math.min(near, d);
        v -= 0.6 * Math.exp(-d * d / 4);
      }
      if (Math.abs(y) > 9) v -= 0.5;
      if (Math.abs(x) > 14) v -= 0.5;
      v += 0.01 * (me.vx * D[i][0] + me.vy * D[i][1]);
      if (v > bv) { bv = v; bm = i; open = near; }
    }
    const along = me.vx * D[bm][0] + me.vy * D[bm][1];
    if (me.wait <= 0 && dF < 2 && open > 1.6 && along < 2 && k.v < 0.1) return act(bm, 3);
    return { move: bm, kick: 0 };
  }

  // Our own shot is on its way in: keep out of it
  if (bs > 6 && b.vx > 0 && evalBall(s, b.vx, b.vy, false, false, false) > 0.7) {
    return { move: 0, kick: 0 };
  }

  if (foeRestart && chaser) {
    // Mark the opponent who is not taking the restart
    const o = isTaker(foes[0]) ? foes[1] : foes[0];
    const dx = -15 - o.x, dy = -o.y, l = hyp(dx, dy) || 1;
    return { move: moveTo(me, o.x + dx / l * 1.2, o.y + dy / l * 1.2), kick: 0 };
  }

  if (meOk && (chaser || danger)) {
    let tx = iMe.x, ty = iMe.y;
    if (foeHas && !danger) {
      const dx = -15 - tx, dy = -ty, l = hyp(dx, dy) || 1;
      tx += dx / l * 0.4; ty += dy / l * 0.4;
    }
    const c = (1 - Math.exp(-3 * Math.min(iMe.t, 4))) / 3;
    let dx = tx - me.x - me.vx * c, dy = ty - me.y - me.vy * c;
    if (hyp(dx, dy) < 0.15) { dx = b.x - me.x; dy = b.y - me.y; }
    const mv = dirTo(dx, dy);
    const along = me.vx * D[mv][0] + me.vy * D[mv][1];
    if (me.wait <= 0 && mv) {
      if (danger && iMe.g > 0 && along < 5) return act(mv, 3);
      if (foeHas && dMe > 1.3 && dMe < 2.6 && along < 3) return act(mv, 3);
    }
    return { move: mv, kick: 0 };
  }

  // Off the ball
  const ourT = Math.min(meOk ? iMe.t : 99, mateOk ? iMate.t : 99);
  const ours = mateRestart || (!foeHas && !foeRestart &&
    ((dMate < 0.9 && dMate < dF) || ourT < foeT - 0.1));
  if (ours) {
    let best = -Infinity, tx = me.x, ty = me.y;
    for (let ox = -4; ox <= 8; ox += 2) {
      const x = clamp(b.x + ox, -11, 10.5);
      for (let y = -7; y <= 7; y += 2) {
        const sx = x - b.x, sy = y - b.y, L = sx * sx + sy * sy || 1e-6;
        let open = 9;
        for (const o of foes) {
          const u = clamp(((o.x - b.x) * sx + (o.y - b.y) * sy) / L, 0, 1);
          open = Math.min(open, hyp(o.x - b.x - sx * u, o.y - b.y - sy * u));
        }
        let v = val(x, y) * Math.min(1, open / 2.5) - 0.012 * hyp(x - me.x, y - me.y);
        if (L < 16) v -= 0.1;
        if (v > best) { best = v; tx = x; ty = y; }
      }
    }
    return { move: moveTo(me, tx, ty), kick: 0 };
  }

  // Cover the goal on the line from the ball, leaning to the free opponent
  const px = b.x + b.vx * 0.2, py = b.y + b.vy * 0.2;
  const dx = px + 15, dy = py, l = hyp(dx, dy) || 1;
  const out = clamp(0.4 * l, 1.3, 9);
  let tx = -15 + dx / l * out, ty = dy / l * out;
  const free = foes[1];
  if (free.x < 0) ty += clamp((free.y - ty) * 0.12, -0.6, 0.6);
  tx = Math.max(tx, -14.4);
  return { move: moveTo(me, tx, ty), kick: 0 };
}

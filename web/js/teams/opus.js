const S = Math.SQRT1_2;
const DIRS = [
  [0, 0], [1, 0], [S, S], [0, 1], [-S, S],
  [-1, 0], [-S, -S], [0, -1], [S, -S]
];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const speed = (a) => Math.hypot(a.vx, a.vy);

// Value of a possession at a point, for us and for them
const ourV = (x, y) => 0.6 * Math.exp(-Math.hypot(15 - x, y) / 8);
const foeV = (x, y) => 0.6 * Math.exp(-Math.hypot(15 + x, y) / 8);

// Distance from a point that player p can still not cover after t seconds
function gap(p, x, y, t) {
  const d = (1 - Math.exp(-3 * t)) / 3;
  return Math.hypot(p.x + p.vx * d - x, p.y + p.vy * d - y) - 6 * (t - d);
}

function ballAt(b, t) {
  const k = (1 - Math.exp(-0.6 * t)) / 0.6;
  return { x: b.x + b.vx * k, y: b.y + b.vy * k };
}

function intercept(p, b) {
  let q = b;
  for (let t = 0; t <= 5; t += 0.1) {
    q = ballAt(b, t);
    q.x = clamp(q.x, -15, 15);
    q.y = clamp(q.y, -10, 10);
    if (gap(p, q.x, q.y, t) <= 0.7) return { t, x: q.x, y: q.y };
  }
  return { t: 5 + dist(p, q) / 6, x: q.x, y: q.y };
}

function steer(me, tx, ty) {
  const wx = tx - me.x - me.vx * 0.22;
  const wy = ty - me.y - me.vy * 0.22;
  if (Math.hypot(wx, wy) < 0.25) return 0;
  let best = 0, bv = -Infinity;
  for (let i = 1; i < 9; i++) {
    const v = DIRS[i][0] * wx + DIRS[i][1] * wy;
    if (v > bv) { bv = v; best = i; }
  }
  return best;
}

function kickDir(me, b, i) {
  const l = Math.hypot(b.x - me.x, b.y - me.y);
  const ux = l > 1e-6 ? (b.x - me.x) / l : 1;
  const uy = l > 1e-6 ? (b.y - me.y) / l : 0;
  const dx = ux + 1.5 * DIRS[i][0], dy = uy + 1.5 * DIRS[i][1];
  const n = Math.hypot(dx, dy);
  if (n < 1e-6 || dx * ux + dy * uy < 0.05) return null;
  return [dx / n, dy / n];
}

function evalKick(s, dir, power, restart, noGoal) {
  const me = s.me;
  const b = {
    x: s.ball.x, y: s.ball.y,
    vx: dir[0] * power + 0.3 * me.vx,
    vy: dir[1] * power + 0.3 * me.vy
  };
  let minM = 3, best = -Infinity, end = null;
  let last = { x: b.x, y: b.y };
  for (let t = 0.1; t <= 2.6; t += 0.05) {
    const q = ballAt(b, t);
    if (Math.abs(q.x) >= 15) {
      const side = q.x > 0 ? 15 : -15;
      const f = (side - last.x) / ((q.x - last.x) || 1e-6);
      const y = last.y + (q.y - last.y) * f;
      if (side > 0) {
        if (Math.abs(y) < 2.75 && !noGoal) {
          const p = clamp(0.45 + minM / 1.6, 0, 1);
          end = p - (1 - p) * 0.03;
        } else end = -0.03;
      } else {
        end = Math.abs(y) < 3.3 ? -1 : -0.3;
      }
      break;
    }
    if (Math.abs(q.y) >= 10) {
      end = -foeV(q.x, q.y) - 0.01;
      break;
    }
    for (const f of s.foes) {
      const extra = f.wait <= 0 ? 0.3 : 0;
      const m = gap(f, q.x, q.y, Math.max(0, t - 0.1)) - 0.7 - extra;
      if (m < minM) minM = m;
    }
    if (minM < -0.7) {
      end = -foeV(q.x, q.y);
      break;
    }
    const safe = clamp(0.3 + minM / 1.5, 0, 1);
    const sp = Math.hypot(b.vx, b.vy) * Math.exp(-0.6 * t);
    const ctl = sp > 10 ? 0.65 : 1;
    if (t > 0.2 && gap(s.mate, q.x, q.y, Math.max(0, t - 0.1)) < 0.6) {
      const p = safe * ctl;
      best = Math.max(best, p * ourV(q.x, q.y) - (1 - p) * foeV(q.x, q.y));
    }
    if (!restart && t > 0.45 && gap(me, q.x, q.y, t - 0.05) < 0.6) {
      const p = safe * ctl * 0.85;
      best = Math.max(best, p * ourV(q.x, q.y) - (1 - p) * foeV(q.x, q.y));
    }
    last = q;
  }
  if (end === null) end = -0.5 * foeV(last.x, last.y);
  return Math.max(best, end);
}

function bestKick(s, restart, noGoal) {
  let r = { move: 0, kick: 1, v: -Infinity };
  for (let i = 0; i < 9; i++) {
    const d = kickDir(s.me, s.ball, i);
    if (!d) continue;
    for (let k = 1; k <= 2; k++) {
      const v = evalKick(s, d, k === 1 ? 13 : 18, restart, noGoal);
      if (v > r.v) r = { move: i, kick: k, v };
    }
  }
  return r;
}

function pressure(s, x, y, t) {
  let d = 99;
  for (const f of s.foes) {
    d = Math.min(d, Math.hypot(f.x + f.vx * t - x, f.y + f.vy * t - y));
  }
  return clamp((d - 0.8) / 2.2, 0.05, 1);
}

function dribble(s) {
  const me = s.me;
  let best = 1, bv = -Infinity;
  for (let i = 1; i < 9; i++) {
    let v = 0;
    for (const t of [0.4, 0.9]) {
      const d = (1 - Math.exp(-3 * t)) / 3;
      const x = me.x + me.vx * d + DIRS[i][0] * 4.2 * (t - d);
      const y = me.y + me.vy * d + DIRS[i][1] * 4.2 * (t - d);
      const p = pressure(s, x, y, t * 0.5);
      v += p * ourV(x, y) - (1 - p) * (foeV(x, y) + 0.05);
      if (Math.abs(y) > 9) v -= 0.3 * (Math.abs(y) - 9);
      if (Math.abs(x) > 14) v -= 0.3 * (Math.abs(x) - 14);
    }
    if (v > bv) { bv = v; best = i; }
  }
  return best;
}

function supportSpot(s) {
  const b = s.ball, me = s.me;
  let best = { x: 0, y: 0 }, bv = -Infinity;
  for (let x = -12; x <= 12; x += 3) {
    if (x > b.x + 10) continue;
    for (let y = -7; y <= 7; y += 3.5) {
      const dx = x - b.x, dy = y - b.y;
      const l = Math.hypot(dx, dy);
      if (l < 4 || l > 14) continue;
      let open = 3;
      for (const f of s.foes) {
        const u = clamp(((f.x - b.x) * dx + (f.y - b.y) * dy) / (l * l), 0, 1);
        open = Math.min(open, Math.hypot(b.x + dx * u - f.x, b.y + dy * u - f.y));
      }
      const v = ourV(x, y) * (0.4 + 0.2 * open) + 0.05 * open
        - 0.01 * Math.hypot(x - me.x, y - me.y);
      if (v > bv) { bv = v; best = { x, y }; }
    }
  }
  return best;
}

function isTaker(p, b) {
  return speed(p) < 0.05 && speed(b) < 0.05 && Math.abs(dist(p, b) - 0.75) < 0.04;
}

function goingIn(b) {
  if (b.vx > -1) return false;
  const k = (-15 - b.x) / b.vx;
  if (k < 0 || k * 0.6 >= 1) return false;
  return Math.abs(b.y + b.vy * k) < 3.4;
}

export default function play(s, memory) {
  const me = s.me, mate = s.mate, b = s.ball, foes = s.foes;
  const m = memory;
  m.tick = (m.tick || 0) + 1;
  if (m.ready === undefined) { m.ready = 0; m.rs = 0; m.ban = null; m.banAt = 0; }

  const dMe = dist(me, b), dMate = dist(mate, b);
  const dFoe = Math.min(dist(foes[0], b), dist(foes[1], b));

  // Our own restarts
  const clear = dFoe > 4.3;
  if (clear && isTaker(me, b)) {
    m.rs++;
    m.ban = 'me';
    m.banAt = m.tick;
    const noGoal = Math.abs(b.y) > 9 && Math.abs(b.x) < 14;
    const r = bestKick(s, true, noGoal);
    if (m.rs > 15 || (m.rs > 3 && r.v > ourV(b.x, b.y) + 0.02)) {
      return { move: r.move, kick: r.kick };
    }
    return { move: 0, kick: 0 };
  }
  m.rs = 0;
  if (clear && isTaker(mate, b)) {
    m.ban = 'mate';
    m.banAt = m.tick;
  } else if (m.ban) {
    const other = m.ban === 'me' ? dMate : dMe;
    if (other < 0.95 || dFoe < 0.95 || m.tick - m.banAt > 40) m.ban = null;
  }

  const canKick = m.tick >= m.ready;

  // On the ball
  if (dMe < 0.9 && m.ban !== 'me' && (dMe <= dMate || dMate > 0.9)) {
    if (dFoe < 0.9 && dFoe < dMe) {
      // The opponent is nearer: only a poke is possible
      if (canKick) {
        let mv = 0, bv = -Infinity;
        const f = foes[0];
        const l = dist(f, b) || 1;
        for (let i = 0; i < 9; i++) {
          const d = kickDir(me, b, i);
          if (!d) continue;
          const v = d[0] + 0.6 * (d[0] * (b.x - f.x) + d[1] * (b.y - f.y)) / l;
          if (v > bv) { bv = v; mv = i; }
        }
        m.ready = m.tick + 5;
        return { move: mv, kick: 1 };
      }
      return { move: steer(me, b.x - 0.2, b.y), kick: 0 };
    }
    if (canKick) {
      const r = bestKick(s, false, false);
      const p = pressure(s, b.x, b.y, 0.2);
      const hold = p * ourV(Math.min(b.x + 1, 14), b.y) - (1 - p) * foeV(b.x, b.y);
      if (r.v > hold + 0.03) {
        m.ready = m.tick + 5;
        return { move: r.move, kick: r.kick };
      }
    }
    return { move: dribble(s), kick: 0 };
  }

  const iMe = intercept(me, b), iMate = intercept(mate, b);
  const tFoe = Math.min(intercept(foes[0], b).t, intercept(foes[1], b).t);
  const cMe = iMe.t + 0.02 * dMe, cMate = iMate.t + 0.02 * dMate;

  let chaser;
  if (m.ban === 'me') chaser = false;
  else if (m.ban === 'mate') chaser = !isTaker(mate, b);
  else if (Math.abs(cMe - cMate) < 1e-9) chaser = me.y < mate.y;
  else chaser = cMe < cMate;

  const danger = goingIn(b) && m.ban !== 'me';
  const foeRestart = isTaker(foes[0], b) || isTaker(foes[1], b);
  let tx, ty, urgent = false;

  if (danger) {
    tx = iMe.x;
    ty = iMe.y;
    if (tx <= -14.9) {
      // Too late for a clean interception, so go for the goal line
      const k = (-15 - b.x) / b.vx;
      tx = -14.6;
      ty = clamp(b.y + b.vy * k, -3, 3);
    }
    urgent = true;
  } else if (chaser && foeRestart) {
    const gx = -15 - b.x, gy = -b.y;
    const l = Math.hypot(gx, gy) || 1;
    const r = Math.min(5.3, l * 0.8);
    tx = b.x + gx / l * r;
    ty = b.y + gy / l * r;
  } else if (chaser) {
    tx = iMe.x;
    ty = iMe.y;
    if (dFoe < 1) tx -= 0.3;
    urgent = tFoe < iMe.t + 0.4;
  } else {
    const ours = Math.min(iMate.t, m.ban === 'me' ? 99 : iMe.t);
    if (!foeRestart && (ours < tFoe - 0.1 || (dMate < 0.9 && dMate < dFoe))) {
      const q = supportSpot(s);
      tx = q.x;
      ty = q.y;
    } else {
      // Cover the goal on the line to the ball
      const q = ballAt(b, 0.2);
      const gx = q.x + 15, gy = q.y;
      const l = Math.hypot(gx, gy) || 1;
      const r = clamp(l * 0.35, 1.2, 8);
      tx = Math.max(-14.4, -15 + gx / l * r);
      ty = gy / l * r;
    }
  }

  const move = steer(me, tx, ty);
  let kick = 0;
  if (urgent && move && me.wait <= 0) {
    const wx = tx - me.x, wy = ty - me.y;
    const l = Math.hypot(wx, wy);
    const d = DIRS[move];
    const along = me.vx * d[0] + me.vy * d[1];
    const aligned = l > 0 && (wx * d[0] + wy * d[1]) / l > 0.92;
    if (aligned && along < 3.5 && l > (danger ? 0.8 : 1.3) && l < 4.5) {
      kick = 3;
      m.ready = m.tick + 6;
    }
  }
  return { move, kick };
}

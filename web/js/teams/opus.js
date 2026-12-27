const Q = Math.SQRT1_2;
const DIR = [[0, 0], [1, 0], [Q, Q], [0, 1], [-Q, Q], [-1, 0], [-Q, -Q], [0, -1], [Q, -Q]];
const hyp = (a, b) => Math.sqrt(a * a + b * b);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const sig = (v) => 1 / (1 + Math.exp(-v));
const ext = (t) => (t > 0 ? (1 - Math.exp(-3 * t)) / 3 : 0);
const roll = (t) => (1 - Math.exp(-0.6 * t)) / 0.6;

// Value of our team having the ball at a point
function ours(x, y) {
  const dx = Math.max(0.3, 15 - x);
  const d = hyp(dx, y);
  const a = Math.atan2(3 - y, dx) - Math.atan2(-3 - y, dx);
  return 0.04 + 0.45 * Math.exp(-d / 8) + 0.12 * Math.min(a, 1.5);
}
const theirs = (x, y) => -1.1 * ours(-x, y);

// Distance still missing for player p to touch a ball at (x, y) at time t
function slack(p, x, y, t, reach, delay) {
  const e = ext(t);
  const tt = Math.max(0, t - delay);
  let r = 6 * (tt - ext(tt));
  if (!(p.wait > 0)) r += 2.1 * ext(tt);
  return hyp(x - p.x - p.vx * e, y - p.y - p.vy * e) - r - reach;
}

function intercept(p, b, reach) {
  let lx = b.x, ly = b.y;
  for (let n = 0; n <= 80; n++) {
    const t = n * 0.05, f = roll(t);
    const x = b.x + b.vx * f, y = b.y + b.vy * f;
    if (Math.abs(x) > 15.1 || Math.abs(y) > 10.1) break;
    lx = x; ly = y;
    if (slack(p, x, y, t, reach, 0) <= 0) return { t, x, y, ok: true };
  }
  return { t: 6 + hyp(p.x - lx, p.y - ly), x: lx, y: ly, ok: false };
}

function goTo(me, tx, ty) {
  const h = clamp(hyp(tx - me.x, ty - me.y) / 6, 0.15, 0.5);
  const e = ext(h), g = 6 * (h - e);
  let best = 0, bd = 1e9;
  for (let i = 0; i < 9; i++) {
    const d = hyp(me.x + me.vx * e + DIR[i][0] * g - tx, me.y + me.vy * e + DIR[i][1] * g - ty);
    if (d < bd - 1e-9) { bd = d; best = i; }
  }
  return best;
}

function run(me, tx, ty, urgent, minDist) {
  const i = goTo(me, tx, ty);
  const d = hyp(tx - me.x, ty - me.y);
  if (urgent && i > 0 && !(me.wait > 0) && d > minDist) {
    const along = me.vx * DIR[i][0] + me.vy * DIR[i][1];
    const c = ((tx - me.x) * DIR[i][0] + (ty - me.y) * DIR[i][1]) / d;
    if (along < 3 && c > 0.9) return { move: i, kick: 3 };
  }
  return { move: i, kick: 0 };
}

function kickDir(me, b, i) {
  let dx = b.x - me.x, dy = b.y - me.y;
  const d = hyp(dx, dy);
  if (d < 1e-6) { dx = 1; dy = 0; } else { dx /= d; dy /= d; }
  const c = dx * DIR[i][0] + dy * DIR[i][1];
  if (1 + 1.5 * c < 0.15) return null;
  const ux = dx + 1.5 * DIR[i][0], uy = dy + 1.5 * DIR[i][1];
  const l = hyp(ux, uy);
  if (l < 1e-6) return null;
  return [ux / l, uy / l];
}

// Expected value of sending the ball off with velocity (vx, vy)
function evalKick(s, vx, vy, restart) {
  const b = s.ball;
  let m = 9, mx = b.x, my = b.y, px = b.x, py = b.y;
  let passV = null, passP = 0;
  const done = (v) => (passV !== null && passV >= v ? { v: passV, p: passP } : { v, p: 0 });
  for (let n = 1; n <= 70; n++) {
    const t = n * 0.05, f = roll(t);
    const x = b.x + vx * f, y = b.y + vy * f;
    if (x > 15 && px < 15) {
      const yc = py + (y - py) * (15 - px) / (x - px);
      if (Math.abs(yc) < 2.9 && !restart) {
        const P = 0.96 * sig((m + 0.1) / 0.35) * clamp((2.9 - Math.abs(yc)) / 0.3, 0, 1);
        const v = P - (1 - P) * 0.04;
        if (passV !== null && passV >= v) return { v: passV, p: passP };
        return { v, p: P };
      }
      return passV !== null ? { v: passV, p: passP } : { v: -0.05, p: 0 };
    }
    if (x < -15) {
      if (passV !== null) return { v: passV, p: passP };
      const yc = px > -15 ? py + (y - py) * (-15 - px) / (x - px) : y;
      return { v: Math.abs(yc) < 3.3 ? -1 : -0.2, p: 0 };
    }
    if (x > 15.05) return passV !== null ? { v: passV, p: passP } : { v: -0.05, p: 0 };
    if (Math.abs(y) > 10.05) {
      return passV !== null ? { v: passV, p: passP } : { v: 0.8 * theirs(x, y), p: 0 };
    }
    for (const q of s.foes) {
      const k = slack(q, x, y, t, 0.75, 0.1);
      if (k < m) { m = k; mx = x; my = y; }
    }
    if (passV === null) {
      const a = slack(s.mate, x, y, t, 0.5, 0.15);
      const c = restart || t < 0.55 ? 9 : slack(s.me, x, y, t, 0.5, 0.1);
      if (Math.min(a, c) <= 0) {
        passP = 0.95 * sig((m - 0.35) / 0.35);
        if (hyp(vx, vy) * Math.exp(-0.6 * t) > 11) passP *= 0.85;
        passV = passP * ours(x, y) + (1 - passP) * theirs(mx, my);
      }
    }
    if (m < -1.2) break;
    px = x; py = y;
  }
  return done(theirs(mx, my) * sig(-m / 0.35));
}

function bestKick(s, restart) {
  const me = s.me, b = s.ball;
  let best = null;
  for (let i = 0; i < 9; i++) {
    const u = kickDir(me, b, i);
    if (!u) continue;
    for (let k = 1; k <= 2; k++) {
      const sp = k === 1 ? 13 : 18;
      const r = evalKick(s, u[0] * sp + 0.3 * me.vx, u[1] * sp + 0.3 * me.vy, restart);
      if (!best || r.v > best.v) best = { v: r.v, p: r.p, i, k };
    }
  }
  return best;
}

function bestDribble(s) {
  const me = s.me, T = 0.6, e = ext(T), g = 4.2 * (T - e);
  let best = null;
  for (let i = 1; i < 9; i++) {
    const x = me.x + me.vx * e + DIR[i][0] * g;
    const y = me.y + me.vy * e + DIR[i][1] * g;
    let v = ours(x, y) + 0.004 * x;
    for (const q of s.foes) {
      const d = hyp(x - q.x - q.vx * e, y - q.y - q.vy * e);
      v -= 0.12 * Math.max(0, (2.5 - d) / 2.5);
    }
    if (Math.abs(y) > 8.8) v -= 0.1 * (Math.abs(y) - 8.8);
    if (x > 14 && Math.abs(y) > 2.4) v -= 0.12 * (x - 14);
    if (x < -13.8) v -= 0.12 * (-13.8 - x);
    if (!best || v > best.v) best = { v, i, x, y };
  }
  return best;
}

function onBall(s, mem, dMe, df, canKick) {
  const me = s.me, b = s.ball;
  if (df < 0.9 && df < dMe) {
    // An opponent is nearer to the ball: poke it loose
    if (canKick) {
      const q = s.foes[0];
      const l = Math.max(0.05, hyp(b.x - q.x, b.y - q.y));
      const ax = (b.x - q.x) / l, ay = (b.y - q.y) / l;
      let bi = 0, bv = -1e9;
      for (let i = 0; i < 9; i++) {
        const u = kickDir(me, b, i);
        if (!u) continue;
        const v = u[0] * ax + u[1] * ay + 0.5 * u[0];
        if (v > bv) { bv = v; bi = i; }
      }
      mem.lastKick = mem.tick;
      mem.poke = true;
      return { move: bi, kick: 1 };
    }
    return { move: goTo(me, b.x + q0(s).vx * 0.1 - 0.2, b.y + q0(s).vy * 0.1), kick: 0 };
  }
  const dr = bestDribble(s);
  let near = 99;
  for (const q of s.foes) {
    near = Math.min(near, hyp(q.x + q.vx * 0.15 - b.x, q.y + q.vy * 0.15 - b.y));
  }
  const pk = clamp(0.35 + 0.2 * (near - 0.7), 0.35, 0.96);
  let hold = pk * ours(dr.x, dr.y) + (1 - pk) * theirs(b.x, b.y);
  if (near > 3 && hyp(15 - b.x, b.y) < 12) hold += 0.15;
  if (canKick) {
    const k = bestKick(s, false);
    if (k && k.v > hold + 0.015) {
      mem.lastKick = mem.tick;
      mem.poke = false;
      return { move: k.i, kick: k.k };
    }
  }
  const along = me.vx * DIR[dr.i][0] + me.vy * DIR[dr.i][1];
  if (near < 1.6 && !(me.wait > 0) && along < 2) {
    mem.lastKick = mem.tick;
    mem.poke = true;
    return { move: dr.i, kick: 3 };
  }
  return { move: dr.i, kick: 0 };
}

function q0(s) { return s.foes[0]; }

// Find a spot where a pass can reach us and that is worth having
function support(s, mem) {
  const me = s.me, b = s.ball, mate = s.mate;
  let best = null;
  const test = (x, y, bonus) => {
    const L = hyp(x - b.x, y - b.y);
    if (L < 3 || L > 17) return;
    let m = 9;
    for (let k = 1; k <= 4; k++) {
      const w = k / 4;
      const t = -Math.log(1 - 0.6 * L * w / 14) / 0.6;
      const qx = b.x + (x - b.x) * w, qy = b.y + (y - b.y) * w;
      for (const q of s.foes) m = Math.min(m, slack(q, qx, qy, t, 0.75, 0.1));
    }
    let v = sig((m - 0.2) / 0.5) * ours(x, y) + bonus;
    v += 0.015 * clamp(m, -4, 1);
    v -= 0.006 * hyp(x - me.x, y - me.y);
    const dm = hyp(x - mate.x, y - mate.y);
    if (dm < 5) v -= 0.03 * (5 - dm);
    if (!best || v > best.v) best = { v, x, y };
  };
  const x0 = clamp(b.x - 6, -12, 5);
  for (let x = x0; x <= 13; x += 2) {
    for (let y = -8; y <= 8; y += 2) test(x, y, 0);
  }
  if (mem.sup) test(mem.sup.x, mem.sup.y, 0.015);
  if (!best) return { move: goTo(me, clamp(b.x + 4, -12, 12), b.y > 0 ? -4 : 4), kick: 0 };
  mem.sup = { x: best.x, y: best.y };
  return { move: goTo(me, best.x, best.y), kick: 0 };
}

// Second defender: guard the goal, lean towards the free opponent
function cover(s, markWeight) {
  const me = s.me, b = s.ball, f = s.foes[1];
  const dx = b.x + 15, dy = b.y, d = Math.max(0.1, hyp(dx, dy));
  const k = clamp(0.4 * d, 1.5, 8);
  let tx = -15 + dx / d * k, ty = dy / d * k;
  let w = markWeight;
  if (w === undefined) {
    const mateBack = s.mate.x < b.x + 0.3 && hyp(s.mate.x - b.x, s.mate.y - b.y) < 3.5;
    w = f.x < 0 && mateBack ? 0.4 : 0.1;
  }
  const gx = -15 - f.x, gy = -f.y, gl = Math.max(0.1, hyp(gx, gy));
  tx += (f.x + gx / gl * 1.2 - tx) * w;
  ty += (f.y + gy / gl * 1.2 - ty) * w;
  return run(me, clamp(tx, -14.5, 14), clamp(ty, -9.5, 9.5), d < 14 && me.x > b.x, 3);
}

function goalCross(b, side) {
  if (b.vx * side < 3) return null;
  const f = (15 * side - b.x) / b.vx;
  if (f < 0 || f * 0.6 >= 0.98) return null;
  const y = b.y + b.vy * f;
  return Math.abs(y) < 3.1 ? { y, t: -Math.log(1 - 0.6 * f) / 0.6 } : null;
}

function isRestart(p, b) {
  return hyp(p.vx, p.vy) < 0.05 && hyp(b.vx, b.vy) < 0.05 &&
    Math.abs(hyp(p.x - b.x, p.y - b.y) - 0.75) < 0.03 &&
    (Math.abs(b.x) > 8 || Math.abs(b.y) > 8);
}

function decide(s, mem) {
  const me = s.me, mate = s.mate, foes = s.foes, b = s.ball;
  mem.tick = (mem.tick || 0) + 1;
  if (mem.lastKick === undefined) mem.lastKick = -99;

  const dMe = hyp(me.x - b.x, me.y - b.y);
  const dMate = hyp(mate.x - b.x, mate.y - b.y);
  const df = Math.min(hyp(foes[0].x - b.x, foes[0].y - b.y), hyp(foes[1].x - b.x, foes[1].y - b.y));

  // The last kick did not happen: allow another try
  if (mem.lastKick === mem.tick - 1 && !mem.poke && dMe < 0.9 && hyp(b.vx, b.vy) < 7) mem.lastKick = -99;
  const canKick = mem.tick - mem.lastKick >= 5;

  // Restarts
  const rMe = isRestart(me, b);
  const rMate = !rMe && isRestart(mate, b);
  const rFoe = !rMe && !rMate && (isRestart(foes[0], b) || isRestart(foes[1], b));
  if (rMe) mem.taker = 1;
  else if (rMate) mem.taker = 2;
  else if (rFoe) mem.taker = 0;
  else if (mem.taker) {
    const other = mem.taker === 1 ? dMate : dMe;
    if (Math.min(other, df) < 0.95 || (Math.abs(b.x) < 0.3 && Math.abs(b.y) < 0.3)) mem.taker = 0;
  }
  if (rMe) {
    mem.rs = (mem.rs || 0) + 1;
    const k = bestKick(s, true);
    if (k && ((k.p > 0.8 && mem.rs >= 3) || mem.rs >= 18)) {
      mem.lastKick = mem.tick;
      mem.poke = false;
      return { move: k.i, kick: k.k };
    }
    return { move: 0, kick: 0 };
  }
  mem.rs = 0;
  if (rMate) return support(s, mem);

  const iMe = intercept(me, b, 0.5);
  const iMate = intercept(mate, b, 0.5);
  const tF = Math.min(intercept(foes[0], b, 0.5).t, intercept(foes[1], b, 0.5).t);

  // Who goes to the ball? Both players work this out the same way.
  let chaser;
  if (mem.taker === 1) chaser = false;
  else if (mem.taker === 2) chaser = true;
  else if (dMe < 0.9 || dMate < 0.9) chaser = dMe < dMate;
  else {
    const a = iMe.t + 0.02 * dMe, c = iMate.t + 0.02 * dMate;
    chaser = a < c || (a === c && me.y > mate.y);
  }

  if (rFoe) {
    if (chaser) {
      const dx = -15 - b.x, dy = -b.y, l = Math.max(0.1, hyp(dx, dy));
      return { move: goTo(me, clamp(b.x + dx / l * 5.4, -14.5, 14.5), clamp(b.y + dy / l * 5.4, -9.5, 9.5)), kick: 0 };
    }
    return cover(s, 0.75);
  }

  // On the ball
  if (dMe < 0.9 && mem.taker !== 1 && (chaser || df < 1.2)) {
    const g = goalCross(b, 1);
    if (!(g && b.vx > 9 && df > 1.5)) return onBall(s, mem, dMe, df, canKick);
  }

  // Our shot is on its way: keep out of it
  const shot = goalCross(b, 1);
  if (shot && Math.abs(shot.y) < 2.8 && b.vx > 6) {
    let m = 9;
    for (let t = 0.05; t < shot.t; t += 0.05) {
      const f = roll(t);
      for (const q of foes) m = Math.min(m, slack(q, b.x + b.vx * f, b.y + b.vy * f, t, 0.75, 0));
    }
    if (m > -0.2) {
      const l = hyp(b.vx, b.vy);
      const nx = -b.vy / l, ny = b.vx / l;
      const off = (me.x - b.x) * nx + (me.y - b.y) * ny;
      if (me.x > b.x - 0.5 && Math.abs(off) < 1.6) {
        const sg = off >= 0 ? 1 : -1;
        return { move: goTo(me, me.x + nx * sg * 2, me.y + ny * sg * 2), kick: 0 };
      }
      return { move: goTo(me, Math.min(me.x + 1, 11), me.y), kick: 0 };
    }
  }

  // A shot at our goal: everyone who can get there blocks it
  const danger = goalCross(b, -1);
  if (danger && mem.taker !== 1 && (chaser || iMe.ok)) {
    if (iMe.ok) return run(me, iMe.x, iMe.y, true, 1.2);
    return run(me, -14.6, clamp(danger.y, -3, 3), true, 1.2);
  }

  const foeHolds = df < 0.95 && df <= dMe && df <= dMate;

  if (chaser) {
    if (foeHolds) {
      const q = foes[0];
      const lead = clamp(dMe / 9, 0.1, 0.6);
      const bx = b.x + q.vx * lead, by = b.y + q.vy * lead;
      const gx = -15 - bx, gy = -by, l = Math.max(0.1, hyp(gx, gy));
      const behind = me.x > b.x + 0.5;
      const sh = Math.min(l, 0.35 + (behind ? Math.min(1.5, 0.3 * dMe) : 0));
      return run(me, bx + gx / l * sh, by + gy / l * sh, b.x < -3 && behind, 2.8);
    }
    return run(me, iMe.x, iMe.y, tF < iMe.t + 0.5, 2.8);
  }

  // Off the ball
  const mateHas = dMate < 0.9 && dMate < df;
  const tO = mem.taker === 1 ? iMate.t : Math.min(iMe.t, iMate.t);
  if (!foeHolds && (mateHas || tO < tF - 0.1)) {
    if (!(b.x < -4 && df < 1.3)) return support(s, mem);
  }
  mem.sup = null;
  return cover(s);
}

export default function play(s, memory) {
  try {
    const a = decide(s, memory);
    if (a && a.move >= 0 && a.move <= 8 && a.kick >= 0 && a.kick <= 3) return a;
  } catch (e) {
    // fall through to the simple chase below
  }
  return { move: goTo(s.me, s.ball.x, s.ball.y), kick: 0 };
}

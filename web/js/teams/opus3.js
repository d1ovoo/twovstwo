const DG = Math.SQRT1_2;
const DIRS = [[0, 0], [1, 0], [DG, DG], [0, 1], [-DG, DG], [-1, 0], [-DG, -DG], [0, -1], [DG, -DG]];
const hyp = (a, b) => Math.sqrt(a * a + b * b);
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const dist = (a, b) => hyp(a.x - b.x, a.y - b.y);

// ball position after t seconds of free rolling
function ballAt(b, t) {
  const k = (1 - Math.exp(-0.6 * t)) / 0.6;
  return { x: b.x + b.vx * k, y: b.y + b.vy * k };
}

// how far inside (positive) a player's reachable disc a point is at time t
function slack(p, t, x, y, r) {
  const k = (1 - Math.exp(-3 * t)) / 3;
  return 6 * (t - k) + r - hyp(x - p.x - p.vx * k, y - p.y - p.vy * k);
}

function intercept(p, b, r) {
  let bs = -1e9, bt = 0, bx = b.x, by = b.y;
  for (let t = 0; t <= 4.001; t += 0.1) {
    const q = ballAt(b, t);
    if (t > 0 && (Math.abs(q.x) > 15.2 || Math.abs(q.y) > 10.2)) break;
    const sl = slack(p, t, q.x, q.y, r);
    if (sl >= 0) return { t: t, x: q.x, y: q.y, ok: true };
    if (sl > bs) { bs = sl; bt = t; bx = q.x; by = q.y; }
  }
  return { t: bt - bs / 6 + 0.5, x: bx, y: by, ok: false };
}

function segInfo(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const l2 = dx * dx + dy * dy || 1e-9;
  const u = clamp(((px - ax) * dx + (py - ay) * dy) / l2, 0, 1);
  return { d: hyp(px - ax - u * dx, py - ay - u * dy), u: u, len: Math.sqrt(l2) };
}

// scoring danger of having the ball at x,y while attacking the goal at 15*sg
function threat(x, y, defs, sg) {
  const gx = 15 * sg;
  const d = hyp(gx - x, 1.2 * y);
  let n = 0;
  for (const p of defs) {
    const i = segInfo(p.x, p.y, x, y, gx, 0);
    if (i.u > 0.03 && i.d < 2.2) n++;
  }
  return 0.75 * Math.exp(-d / 9) * (n === 0 ? 1.5 : n === 1 ? 1 : 0.85);
}

function goTo(me, tx, ty, run) {
  const dx = tx - me.x, dy = ty - me.y, L = hyp(dx, dy);
  if (L < 0.12 && !run) return 0;
  const sp = run ? 6 : Math.min(6, 2.5 * L);
  const wx = L > 1e-6 ? (dx / L) * sp : 0, wy = L > 1e-6 ? (dy / L) * sp : 0;
  let best = 0, bv = 1e9;
  for (let m = 0; m < 9; m++) {
    const ex = 0.74 * me.vx + 0.26 * 6 * DIRS[m][0] - wx;
    const ey = 0.74 * me.vy + 0.26 * 6 * DIRS[m][1] - wy;
    const e = ex * ex + ey * ey;
    if (e < bv - 1e-9) { bv = e; best = m; }
  }
  return best;
}

function nearestDir(dx, dy) {
  const L = hyp(dx, dy) || 1e-9;
  let m = 1, c = -2;
  for (let i = 1; i < 9; i++) {
    const q = (DIRS[i][0] * dx + DIRS[i][1] * dy) / L;
    if (q > c) { c = q; m = i; }
  }
  return { m: m, c: c };
}

function simKick(b, vx, vy, me, mate, foes, selfOk, canGoal) {
  const k = { x: b.x, y: b.y, vx: vx, vy: vy };
  const ours = [me, mate];
  let tM = 99, lM = null, tF = 99, lF = null, minM = 9, exit = null, goal = false, own = false;
  let px = b.x, py = b.y;
  for (let t = 0.05; t < 3.5; t += 0.05) {
    const q = ballAt(k, t);
    if (Math.abs(q.x) > 15) {
      const gx = q.x > 0 ? 15 : -15;
      const f = (gx - px) / ((q.x - px) || 1e-9);
      const yc = py + (q.y - py) * f;
      if (gx > 0 && Math.abs(yc) < 2.75) goal = true;
      if (gx < 0 && Math.abs(yc) < 3.3) own = true;
      exit = { x: gx, y: clamp(yc, -10, 10) };
      break;
    }
    if (Math.abs(q.y) > 10) { exit = { x: q.x, y: q.y > 0 ? 10 : -10 }; break; }
    for (const p of foes) {
      const ahead = (p.x - b.x) * vx + (p.y - b.y) * vy > 0;
      if (!ahead && t < 0.149) continue;
      const sl = slack(p, t, q.x, q.y, 0.75);
      if (-sl < minM) minM = -sl;
      if (sl > -0.1 && tF > 90) { tF = t; lF = q; }
    }
    if (tM > 90) {
      if (t > 0.12 && slack(mate, t - 0.1, q.x, q.y, 0.6) > 0) { tM = t; lM = q; }
      else if (selfOk && t > 0.5 && slack(me, t - 0.1, q.x, q.y, 0.5) > 0) { tM = t; lM = q; }
    }
    px = q.x; py = q.y;
  }
  if (own) return { v: -1, p: 0, shot: false };
  let v, P = 0;
  if (tM > 90 && tF > 90) {
    const e = exit || { x: px, y: py };
    v = -0.7 * threat(e.x, e.y, ours, -1);
  } else {
    if (tM > 90) P = 0.04;
    else if (tF > 90) P = 0.95;
    else P = clamp(0.5 + (tF - tM) * 1.4, 0.04, 0.95);
    const a = lM || lF, c = lF || lM;
    v = P * 0.95 * threat(a.x, a.y, foes, 1) - (1 - P) * threat(c.x, c.y, ours, -1);
  }
  if (goal && canGoal) {
    const S = 0.97 / (1 + Math.exp(-4 * minM));
    const sv = S - (1 - S) * 0.05;
    if (sv > v) return { v: sv, p: S, shot: true };
  }
  return { v: v, p: P, shot: false };
}

function bestKick(s, selfOk, canGoal) {
  const me = s.me, b = s.ball;
  let ux = b.x - me.x, uy = b.y - me.y;
  const L = hyp(ux, uy);
  if (L < 1e-4) { ux = 1; uy = 0; } else { ux /= L; uy /= L; }
  let best = null;
  for (let m = 0; m < 9; m++) {
    let dx = ux + 1.5 * DIRS[m][0], dy = uy + 1.5 * DIRS[m][1];
    if (dx * ux + dy * uy < 0.1) continue;
    const l = hyp(dx, dy) || 1;
    dx /= l; dy /= l;
    for (let k = 1; k <= 2; k++) {
      const sp = k === 1 ? 13 : 18;
      const r = simKick(b, dx * sp + 0.3 * me.vx, dy * sp + 0.3 * me.vy, me, s.mate, s.foes, selfOk, canGoal);
      if (!best || r.v > best.v) best = { v: r.v, p: r.p, shot: r.shot, move: m, kick: k };
    }
  }
  return best;
}

function bestDribble(s) {
  const me = s.me, T = 0.6, k = (1 - Math.exp(-3 * T)) / 3;
  const ours = [me, s.mate];
  let best = { v: -9, move: 1 };
  for (let m = 1; m < 9; m++) {
    const x = me.x + me.vx * k + DIRS[m][0] * 4.2 * (T - k);
    const y = me.y + me.vy * k + DIRS[m][1] * 4.2 * (T - k);
    let P = 0.97;
    for (const f of s.foes) {
      const sl = -slack(f, T, x, y, 0.9);
      P = Math.min(P, clamp(0.55 + 0.35 * sl, 0.08, 0.97));
    }
    if (Math.abs(y) > 9.2 || x > 14.2 || x < -14.3) P = Math.min(P, 0.05);
    const v = P * threat(x, y, s.foes, 1) - (1 - P) * threat(x, y, ours, -1);
    if (v > best.v) best = { v: v, move: m };
  }
  return best;
}

function supportSpot(s, from, lead) {
  const me = s.me;
  let bx = me.x, by = me.y, bv = -1e9;
  for (let ox = -5; ox <= 11; ox += 2) {
    const x = clamp(from.x + ox, -12, 12.5);
    for (let y = -8; y <= 8; y += 2) {
      let lane = 1.5, space = 5;
      for (const f of s.foes) {
        const i = segInfo(f.x, f.y, from.x, from.y, x, y);
        lane = Math.min(lane, i.d - 0.8 - 0.2 * i.u * i.len);
        space = Math.min(space, hyp(f.x - x, f.y - y));
      }
      lane = Math.max(lane, -2);
      const db = hyp(x - from.x, y - from.y);
      let v = 3 * threat(x, y, s.foes, 1) + 0.3 * lane + 0.1 * space - 0.05 * hyp(x - me.x, y - me.y);
      if (db < 4.5) v -= 0.3 * (4.5 - db);
      if (db > 12) v -= 0.1 * (db - 12);
      if (lead > 0) v -= 0.04 * Math.max(0, x - 3);
      if (v > bv) { bv = v; bx = x; by = y; }
    }
  }
  return { x: bx, y: by };
}

function guardSpot(s, b) {
  const dx = b.x + 15, dy = b.y, D = hyp(dx, dy) || 1;
  const r = clamp(0.42 * D, 1.3, 6);
  let x = -15 + (dx / D) * r, y = (dy / D) * r;
  const f = dist(s.foes[0], s.ball) > dist(s.foes[1], s.ball) ? s.foes[0] : s.foes[1];
  if (f.x < 3) {
    const ex = f.x + 15, E = hyp(ex, f.y) || 1, q = Math.min(r, 0.5 * E);
    x += 0.2 * (-15 + (ex / E) * q - x);
    y += 0.2 * ((f.y / E) * q - y);
  }
  return { x: Math.max(x, -14.4), y: y };
}

function isTaker(p, b) {
  return hyp(p.vx, p.vy) < 0.05 && hyp(b.vx, b.vy) < 0.05 && Math.abs(dist(p, b) - 0.75) < 0.04;
}

// where a free ball crosses the goal line at 15*sg, or null
function goalLineY(b, sg) {
  if (b.vx * sg < 1) return null;
  const need = ((15 * sg - b.x) / b.vx) * 0.6;
  if (need >= 1 || need < 0) return null;
  return b.y + (b.vy * need) / 0.6;
}

function think(s, mem) {
  const me = s.me, mate = s.mate, foes = s.foes, b = s.ball;
  if (mem.tick === undefined) {
    mem.tick = 0; mem.lock = -99; mem.lead = 0; mem.lx = 0; mem.rs = 0;
    mem.nt = null; mem.ntEnd = 0; mem.still = 0; mem.ch = null;
  }
  mem.tick++;
  const now = mem.tick;
  const bs = hyp(b.vx, b.vy);

  // goals: the ball jumps back to the middle
  if (hyp(b.x, b.y) < 0.3 && bs < 0.1 && Math.abs(mem.lx) > 11) {
    mem.lead += mem.lx > 0 ? 1 : -1;
    mem.nt = null; mem.ch = null;
  }
  mem.lx = b.x;

  const dMe = dist(me, b), dMate = dist(mate, b);
  const dF = Math.min(dist(foes[0], b), dist(foes[1], b));

  // restarts
  if (mem.nt) {
    const other = mem.nt === 'me' ? dMate : dMe;
    if (other < 1 || dF < 1 || now > mem.ntEnd) mem.nt = null;
  }
  const myRestart = isTaker(me, b);
  const mateRestart = !myRestart && isTaker(mate, b);
  const foeRestart = !myRestart && !mateRestart && (isTaker(foes[0], b) || isTaker(foes[1], b));
  if (myRestart) { mem.nt = 'me'; mem.ntEnd = now + 30; }
  else if (mateRestart) { mem.nt = 'mate'; mem.ntEnd = now + 30; }

  if (myRestart) {
    mem.rs++;
    const k = bestKick(s, false, Math.abs(b.y) < 9);
    if (k && ((mem.rs >= 7 && k.p > 0.75 && k.v > 0.03) || mem.rs >= 26)) {
      mem.lock = now + 5;
      return { move: k.move, kick: k.kick };
    }
    return { move: 0, kick: 0 };
  }
  mem.rs = 0;

  // timing of everybody to the ball
  const iMe = intercept(me, b, 0.6), iMate = intercept(mate, b, 0.6);
  const tFoe = Math.min(intercept(foes[0], b, 0.6).t, intercept(foes[1], b, 0.6).t);

  let chaser;
  if (mem.nt === 'me') chaser = false;
  else if (mem.nt === 'mate') chaser = true;
  else {
    const a = iMe.t + 0.02 * dMe, c = iMate.t + 0.02 * dMate;
    if (mem.ch === true) chaser = a - 0.1 <= c;
    else if (mem.ch === false) chaser = a < c - 0.1;
    else chaser = a !== c ? a < c : me.y > mate.y;
  }
  mem.ch = chaser;

  // on the ball
  const mateHas = dMate < 0.9 && dMate < dMe;
  if (dMe < 0.89 && !mateHas && mem.nt !== 'me') {
    const canKick = now >= mem.lock;
    if (dF < 0.9 && dF < dMe) {
      // an opponent is nearer: fight for the ball, poke it away near our goal
      if (canKick && b.x < -8) {
        const away = nearestDir(b.x + 15, b.y * 1.5);
        const ux = b.x - me.x + 1.5 * DIRS[away.m][0] * dMe;
        if (ux > 0) {
          mem.lock = now + 5;
          return { move: away.m, kick: 2 };
        }
      }
      const gx = -15 - b.x, gy = -b.y, g = hyp(gx, gy) || 1;
      return { move: goTo(me, b.x + (gx / g) * 0.25 + b.vx * 0.1, b.y + (gy / g) * 0.25 + b.vy * 0.1, true), kick: 0 };
    }
    const dr = bestDribble(s);
    mem.still = hyp(me.vx, me.vy) < 0.3 ? mem.still + 1 : 0;
    if (canKick) {
      const k = bestKick(s, true, true);
      if (k && (k.v > dr.v + 0.02 || mem.still > 15)) {
        mem.lock = now + 5;
        mem.still = 0;
        return { move: k.move, kick: k.kick };
      }
    }
    return { move: dr.move, kick: 0 };
  }
  mem.still = 0;

  // our own shot is on its way in: keep out of its path
  const loose = dF > 0.9 && dMate > 0.9;
  const yGoal = goalLineY(b, 1);
  if (loose && yGoal !== null && Math.abs(yGoal) < 2.8 && b.vx > 6) {
    let clear = true;
    for (let t = 0.05; t < 2.5 && clear; t += 0.05) {
      const q = ballAt(b, t);
      if (q.x > 15) break;
      for (const f of foes) if (slack(f, t, q.x, q.y, 0.75) > 0.3) clear = false;
    }
    if (clear) {
      const i = segInfo(me.x, me.y, b.x, b.y, 15, yGoal);
      if (i.d < 1.5) {
        const nx = -(yGoal - b.y), ny = 15 - b.x, n = hyp(nx, ny) || 1;
        const side = (me.x - b.x) * nx + (me.y - b.y) * ny >= 0 ? 1 : -1;
        return { move: goTo(me, me.x + (side * nx / n) * 2, me.y + (side * ny / n) * 2, true), kick: 0 };
      }
      if (chaser) return { move: goTo(me, 9, yGoal > 0 ? -2 : 2, false), kick: 0 };
    }
  }

  // opponents' restart: one marks the receiver, the other guards the goal
  if (foeRestart) {
    if (chaser) {
      const f = dist(foes[0], b) > dist(foes[1], b) ? foes[0] : foes[1];
      const dx = b.x - f.x, dy = b.y - f.y, l = hyp(dx, dy) || 1;
      let tx = f.x + (dx / l) * 1.3 - 0.4, ty = f.y + (dy / l) * 1.3;
      const ex = tx - b.x, ey = ty - b.y, e = hyp(ex, ey) || 1;
      if (e < 5.3) { tx = b.x + (ex / e) * 5.3; ty = b.y + (ey / e) * 5.3; }
      return { move: goTo(me, clamp(tx, -14, 14), clamp(ty, -9, 9), false), kick: 0 };
    }
    const g = guardSpot(s, b);
    return { move: goTo(me, g.x, g.y, false), kick: 0 };
  }

  // a shot at our goal: whoever can reach it goes for it
  const yOwn = goalLineY(b, -1);
  const danger = yOwn !== null && Math.abs(yOwn) < 3.3 && b.vx < -5 && dMate > 0.9;

  if ((chaser || (danger && (iMe.ok || !iMate.ok))) && mem.nt !== 'me') {
    let tx = iMe.x, ty = iMe.y;
    if (dF < 1 && !danger) {
      // stay on the goal side of an opponent who has the ball
      const gx = -15 - tx, gy = -ty, g = hyp(gx, gy) || 1;
      tx += (gx / g) * 0.35;
      ty += (gy / g) * 0.35;
    }
    const dx = tx - me.x, dy = ty - me.y, L = hyp(dx, dy);
    if (me.wait <= 0 && L > 0.5) {
      const along = (me.vx * dx + me.vy * dy) / L;
      const n = nearestDir(dx, dy);
      const contest = L > 2.5 && Math.abs(tFoe - iMe.t) < 0.6 && dF > 0.9;
      const save = danger && !iMe.ok;
      if (along < 3 && ((contest && n.c > 0.93) || (save && n.c > 0.8))) {
        mem.lock = Math.max(mem.lock, now + 5);
        return { move: n.m, kick: 3 };
      }
    }
    return { move: goTo(me, tx, ty, L > 0.3), kick: 0 };
  }

  // off the ball
  const oursNow = mateRestart || (mateHas && dMate < dF) || (dF > 0.9 && iMate.t < tFoe - 0.05);
  let spot;
  if (oursNow) {
    const from = mateRestart || mateHas ? { x: b.x, y: b.y } : { x: iMate.x, y: iMate.y };
    spot = supportSpot(s, from, mem.lead);
  } else {
    spot = guardSpot(s, ballAt(b, 0.2));
  }
  // after taking a restart, do not touch the ball again
  if (mem.nt === 'me' && dMe < 1.6) {
    const l = dMe || 1;
    spot = { x: me.x + ((me.x - b.x) / l) * 2, y: me.y + ((me.y - b.y) / l) * 2 };
  }
  return { move: goTo(me, clamp(spot.x, -14.5, 14.3), clamp(spot.y, -9.3, 9.3), false), kick: 0 };
}

export default function play(s, memory) {
  try {
    const a = think(s, memory);
    return { move: a.move | 0, kick: a.kick | 0 };
  } catch (e) {
    return { move: goTo(s.me, s.ball.x, s.ball.y, true), kick: 0 };
  }
}

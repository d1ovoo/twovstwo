export default function play(s, memory) {
  const R = Math.SQRT1_2;
  const DIRS = [[0, 0], [1, 0], [R, R], [0, 1], [-R, R], [-1, 0], [-R, -R], [0, -1], [R, -R]];
  const me = s.me, mate = s.mate, foes = s.foes, ball = s.ball;
  const hyp = Math.hypot;
  const dist = (a, b) => hyp(a.x - b.x, a.y - b.y);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);

  memory.f = (memory.f || 0) + 1;
  const frame = memory.f;
  if (memory.kickReady === undefined) memory.kickReady = 0;

  const dMe = dist(me, ball);
  const dMate = dist(mate, ball);
  const dF0 = dist(foes[0], ball);
  const dF1 = dist(foes[1], ball);
  const ballSpeed = hyp(ball.vx, ball.vy);

  // ---------- restarts ----------
  const isTaker = (p) => {
    const d = dist(p, ball);
    return ballSpeed < 0.05 && hyp(p.vx, p.vy) < 0.05 && d > 0.71 && d < 0.79;
  };
  const myRestart = isTaker(me);
  const mateRestart = !myRestart && isTaker(mate);
  memory.rs = myRestart ? (memory.rs || 0) + 1 : 0;

  // whoever took a restart may not touch again until somebody else does
  if (myRestart) memory.lock = { who: "me", until: frame + 25 };
  else if (mateRestart) memory.lock = { who: "mate", until: frame + 25 };
  else if (memory.lock) {
    const l = memory.lock;
    const otherTouch = dF0 < 0.9 || (l.who === "me" ? dMate < 0.9 : dMe < 0.9);
    if (otherTouch || frame > l.until) memory.lock = null;
  }
  const meLocked = !!memory.lock && memory.lock.who === "me" && !myRestart;
  const mateLocked = !!memory.lock && memory.lock.who === "mate" && !mateRestart;

  // ---------- values ----------
  const value = (x, y) => {
    x = clamp(x, -15, 15);
    y = clamp(y, -10, 10);
    const near = Math.max(0, 1 - hyp(15 - x, y * 1.3) / 14);
    return 1 + 2 * (x + 15) / 30 + 2.5 * near;
  };
  const foeValue = (x, y) => value(-x, y);

  // can player p be at (x,y) after time t? negative result means yes
  const gap = (p, x, y, t, radius, quickBonus) => {
    const tt = Math.max(0, t - 0.08);
    const k = (1 - Math.exp(-3 * tt)) / 3;
    let reach = 6 * (tt - k) + radius;
    if (quickBonus && p.wait <= t) reach += quickBonus * Math.min(1, t * 2.5);
    return hyp(x - p.x - p.vx * k, y - p.y - p.vy * k) - reach;
  };

  // ---------- kick simulation ----------
  const evalKick = (move, speed, restart) => {
    let ux = ball.x - me.x, uy = ball.y - me.y;
    const ul = hyp(ux, uy) || 1;
    ux /= ul; uy /= ul;
    let wx = ux + 1.5 * DIRS[move][0], wy = uy + 1.5 * DIRS[move][1];
    if (wx * ux + wy * uy < 0.05) return null;
    const wl = hyp(wx, wy);
    const vx = wx / wl * speed + 0.3 * me.vx;
    const vy = wy / wl * speed + 0.3 * me.vy;

    let tUs = 9, tFoe = 9, usX = 0, usY = 0, foeX = 0, foeY = 0;
    let goalMargin = 9;
    let t = 0;
    while (t < 3.6) {
      t += t < 0.99 ? 0.05 : 0.1;
      const k = (1 - Math.exp(-0.6 * t)) / 0.6;
      const x = ball.x + vx * k, y = ball.y + vy * k;

      if (x > 15 && Math.abs(y) < 2.8 && tFoe > 8 && tUs > 8) {
        if (restart && Math.abs(ball.y) > 9.5 && Math.abs(ball.x) < 14.5) {
          return { v: -2, goal: 0, pUs: 0 };
        }
        const p = 1 / (1 + Math.exp(-(goalMargin + 0.1) * 5));
        return { v: p * 10 + (1 - p) * -1.5, goal: p, pUs: p };
      }
      if (x < -15 && Math.abs(y) < 3.3 && tUs > 8) {
        return { v: -10, goal: 0, pUs: 0 };
      }
      if (Math.abs(x) > 15 || Math.abs(y) > 10) {
        if (tUs > 8 && tFoe > 8) {
          const cx = clamp(x, -14, 14), cy = clamp(y, -10, 10);
          return { v: -foeValue(cx, cy) - 0.4, goal: 0, pUs: 0 };
        }
        break;
      }

      for (const f of foes) {
        const g = gap(f, x, y, t, 0.85, 0.7);
        if (g < goalMargin) goalMargin = g;
        if (g < 0 && tFoe > 8) { tFoe = t; foeX = x; foeY = y; }
      }
      if (tUs > 8) {
        const mateOk = gap(mate, x, y, t, 0.75, 0) < 0 && t > 0.15;
        const meOk = !restart && t > 0.55 && gap(me, x, y, t, 0.7, 0) < 0;
        if (mateOk || meOk) { tUs = t; usX = x; usY = y; }
      }
      if (tUs < 8 && tFoe < 8) break;
      if (tUs < 8 && t > tUs + 0.6) break;
      if (tFoe < 8 && t > tFoe + 0.6) break;
    }
    if (tUs > 8 && tFoe > 8) {
      const k = (1 - Math.exp(-0.6 * t)) / 0.6;
      const x = ball.x + vx * k, y = ball.y + vy * k;
      return { v: 0.5 * (value(x, y) - foeValue(x, y)), goal: 0, pUs: 0.5 };
    }
    const pUs = 1 / (1 + Math.exp(-(tFoe - tUs - 0.08) / 0.14));
    const good = tUs < 8 ? value(usX, usY) : 0;
    const bad = tFoe < 8 ? foeValue(foeX, foeY) : foeValue(usX, usY);
    return { v: pUs * good - (1 - pUs) * bad, goal: 0, pUs };
  };

  const bestKick = (speeds, restart) => {
    let best = null;
    for (let m = 0; m <= 8; m++) {
      for (let i = 0; i < speeds.length; i++) {
        const r = evalKick(m, speeds[i][1], restart);
        if (r && (!best || r.v > best.v)) {
          best = { v: r.v, goal: r.goal, pUs: r.pUs, move: m, kick: speeds[i][0] };
        }
      }
    }
    return best;
  };

  // ---------- movement ----------
  const nearestDir = (dx, dy) => {
    let best = 1, bd = -Infinity;
    for (let i = 1; i <= 8; i++) {
      const d = DIRS[i][0] * dx + DIRS[i][1] * dy;
      if (d > bd) { bd = d; best = i; }
    }
    return best;
  };

  const moveTo = (tx, ty) => {
    const dx = tx - me.x, dy = ty - me.y;
    const d = hyp(dx, dy);
    if (d < 0.25 && hyp(me.vx, me.vy) < 1) return 0;
    const sp = Math.min(6, d * 3);
    const wx = d > 0 ? dx / d * sp : 0, wy = d > 0 ? dy / d * sp : 0;
    const cx = me.vx + (wx - me.vx) * 1.8, cy = me.vy + (wy - me.vy) * 1.8;
    let best = 0, bd = Infinity;
    for (let i = 0; i <= 8; i++) {
      const e = hyp(DIRS[i][0] * 6 - cx, DIRS[i][1] * 6 - cy);
      if (e < bd) { bd = e; best = i; }
    }
    return best;
  };

  const runTo = (tx, ty, t) => {
    const k = (1 - Math.exp(-3 * t)) / 3;
    const dx = tx - me.x - me.vx * k, dy = ty - me.y - me.vy * k;
    if (hyp(dx, dy) < 0.15) return moveTo(tx, ty);
    return nearestDir(dx, dy);
  };

  const quick = (move) => {
    memory.kickReady = frame + 5;
    return { move, kick: 3 };
  };

  // ---------- own restart ----------
  if (myRestart) {
    const b = bestKick([[1, 13], [2, 18]], true);
    if (!b) return { move: 0, kick: 1 };
    const n = memory.rs;
    if (b.goal > 0.65 || (n >= 6 && b.pUs > 0.85 && b.v > 1.6) ||
        (n >= 16 && b.pUs > 0.65) || n >= 28) {
      memory.kickReady = frame + 5;
      return { move: b.move, kick: b.kick };
    }
    return { move: 0, kick: 0 };
  }

  // ---------- dribbling ----------
  const dribbleDir = () => {
    let best = 1, bs = -Infinity;
    for (let i = 1; i <= 8; i++) {
      const dx = DIRS[i][0], dy = DIRS[i][1];
      const qx = me.x + dx * 2, qy = me.y + dy * 2;
      const bx = qx + dx * 0.7, by = qy + dy * 0.7;
      let sc = value(bx, by) * 1.4;
      for (const f of foes) {
        const fx = f.x + f.vx * 0.35, fy = f.y + f.vy * 0.35;
        const d1 = hyp(qx - fx, qy - fy);
        const d2 = hyp((me.x + qx) / 2 - fx, (me.y + qy) / 2 - fy);
        const d3 = hyp(bx - fx, by - fy);
        sc -= Math.max(0, 3 - Math.min(d1, d2, d3)) * 0.8;
      }
      if (Math.abs(by) > 9.3) sc -= 3;
      if (bx < -14 || (bx > 14.4 && Math.abs(by) > 2.6)) sc -= 3;
      sc += 0.04 * (dx * me.vx + dy * me.vy);
      if (sc > bs) { bs = sc; best = i; }
    }
    return best;
  };

  // ---------- ball within reach ----------
  if (dMe < 0.89 && !meLocked) {
    const contested = dF0 < 0.9 && dF0 < dMe;
    const ready = frame >= memory.kickReady;
    if (contested) {
      if (ready) {
        const b = bestKick([[1, 3]], false);
        if (b) {
          memory.kickReady = frame + 5;
          return { move: b.move, kick: b.kick };
        }
      }
      return { move: nearestDir(ball.x - me.x, ball.y - me.y), kick: 0 };
    }

    const dir = dribbleDir();
    let pressure = 99;
    for (const f of foes) {
      const d = hyp(f.x + f.vx * 0.25 - ball.x, f.y + f.vy * 0.25 - ball.y);
      if (d < pressure) pressure = d;
    }
    const keep = clamp((pressure - 0.6) / 2.4, 0.15, 1);
    const ax = ball.x + DIRS[dir][0] * 2, ay = ball.y + DIRS[dir][1] * 2;
    const hold = keep * (value(ax, ay) + 0.15) - (1 - keep) * foeValue(ball.x, ball.y);

    if (ready) {
      const b = bestKick([[2, 18], [1, 13]], false);
      if (b && (b.goal > 0.75 || b.v > hold + 0.2)) {
        memory.kickReady = frame + 5;
        return { move: b.move, kick: b.kick };
      }
    }
    if (me.wait <= 0 && pressure < 2 && pressure > 0.8) {
      const qx = ball.x + DIRS[dir][0] * 1.5, qy = ball.y + DIRS[dir][1] * 1.5;
      const free = foes.every((f) => hyp(f.x - qx, f.y - qy) > 1.4);
      if (free && Math.abs(qy) < 9 && Math.abs(qx) < 13.8) return quick(dir);
    }
    return { move: dir, kick: 0 };
  }

  // ---------- who has the ball / who gets there ----------
  let holder = null, hd = 1.05;
  const all = [[me, "me", dMe], [mate, "mate", dMate], [foes[0], "foe", dF0], [foes[1], "foe", dF1]];
  for (const [p, who, d] of all) {
    if ((who === "me" && meLocked) || (who === "mate" && mateLocked)) continue;
    if (d < hd) { hd = d; holder = { p, who }; }
  }

  const path = [];
  let goalTime = 99;
  {
    const held = holder !== null;
    for (let i = 1; i <= 40; i++) {
      const t = i * 0.1;
      const k = held ? Math.min(t, 0.8) : (1 - Math.exp(-0.6 * t)) / 0.6;
      let x = ball.x + ball.vx * k, y = ball.y + ball.vy * k;
      if (x < -15 && Math.abs(y) < 3.2 && goalTime > 90) goalTime = t;
      x = clamp(x, -14.8, 14.8);
      y = clamp(y, -9.8, 9.8);
      path.push({ t, x, y });
    }
  }
  const intercept = (p) => {
    for (const q of path) {
      if (gap(p, q.x, q.y, q.t, 0.75, 0) < 0) return q;
    }
    const q = path[path.length - 1];
    return { t: q.t + dist(p, q) / 6, x: q.x, y: q.y };
  };
  const iMe = intercept(me), iMate = intercept(mate);
  const tFoe = Math.min(intercept(foes[0]).t, intercept(foes[1]).t);

  const cost = (p, i) => {
    let c = i.t + dist(p, i) * 0.03;
    if (p.x > ball.x + 0.5 && (ball.x < 6 || (holder && holder.who === "foe"))) c += 0.3;
    return c;
  };
  const cMe = meLocked ? 99 : cost(me, iMe);
  const cMate = mateLocked ? 99 : cost(mate, iMate);
  let chaser = cMe < cMate - 1e-9 || (Math.abs(cMe - cMate) <= 1e-9 && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));
  if (holder && holder.who === "mate") chaser = false;
  if (mateRestart) chaser = false;

  let ourBall;
  if (holder) ourBall = holder.who !== "foe";
  else ourBall = Math.min(meLocked ? 99 : iMe.t, mateLocked ? 99 : iMate.t) < tFoe + 0.1;
  if (mateRestart) ourBall = true;
  const foeRestart = isTaker(foes[0]) || isTaker(foes[1]);
  if (foeRestart) ourBall = false;

  // shot heading at our goal: anyone who can block it does
  if (goalTime < 90 && !meLocked && iMe.t <= goalTime) {
    const move = runTo(iMe.x, iMe.y, iMe.t);
    if (me.wait <= 0 && dMe > 1.2 && gap(me, iMe.x, iMe.y, iMe.t, 0.4, 0) > -0.3) return quick(move);
    return { move, kick: 0 };
  }

  // ---------- chaser ----------
  if (chaser && !foeRestart) {
    if (holder && holder.who === "foe") {
      const h = holder.p;
      let gx = -15 - ball.x, gy = -ball.y;
      const gl = hyp(gx, gy) || 1;
      gx /= gl; gy /= gl;
      const goalSide = (me.x - ball.x) * gx + (me.y - ball.y) * gy;
      let tx, ty;
      if (goalSide > -0.2) {
        const lead = clamp(dMe / 8, 0.05, 0.4);
        tx = ball.x + h.vx * lead + gx * Math.min(0.5, dMe * 0.15);
        ty = ball.y + h.vy * lead + gy * Math.min(0.5, dMe * 0.15);
      } else {
        const ahead = clamp(dMe * 0.5, 0.6, 3);
        tx = ball.x + h.vx * 0.4 + gx * ahead;
        ty = ball.y + h.vy * 0.4 + gy * ahead;
      }
      const move = moveTo(tx, ty);
      if (me.wait <= 0 && move !== 0) {
        if (goalSide > 0 && dMe > 1.1 && dMe < 2.4) {
          return quick(nearestDir(ball.x + ball.vx * 0.2 - me.x, ball.y + ball.vy * 0.2 - me.y));
        }
        if (goalSide < -1 && dMe < 6) return quick(move);
      }
      return { move, kick: 0 };
    }

    let tx = iMe.x, ty = iMe.y;
    const margin = tFoe - iMe.t;
    if (margin > 0.45) {
      // time to get behind the ball
      let ax = 15 - iMe.x, ay = -iMe.y * 0.8;
      const al = hyp(ax, ay) || 1;
      ax /= al; ay /= al;
      const d = hyp(iMe.x - me.x, iMe.y - me.y);
      const front = (me.x - iMe.x) * ax + (me.y - iMe.y) * ay;
      tx -= ax * 0.55;
      ty -= ay * 0.55;
      if (front > 0 && d < 3.5) {
        const side = (me.x - iMe.x) * -ay + (me.y - iMe.y) * ax >= 0 ? 1 : -1;
        tx += -ay * side * 1.0;
        ty += ax * side * 1.0;
      }
    }
    const move = runTo(tx, ty, iMe.t);
    const d = hyp(tx - me.x, ty - me.y);
    if (me.wait <= 0 && move !== 0 && margin < 0.25 && margin > -0.5 && d > 1.6 && d < 7) {
      const speedTo = (me.vx * (tx - me.x) + me.vy * (ty - me.y)) / d;
      const dd = DIRS[move];
      if (speedTo < 4.5 && (dd[0] * (tx - me.x) + dd[1] * (ty - me.y)) / d > 0.9) return quick(move);
    }
    return { move, kick: 0 };
  }

  // ---------- support in attack ----------
  if (ourBall) {
    const taker = mateRestart;
    const cur = taker ? ball : (holder ? ball : iMate);
    let best = null, bs = -Infinity;
    for (let x = -11; x <= 13; x += 2) {
      for (let y = -8; y <= 8; y += 2) {
        const d = hyp(x - cur.x, y - cur.y);
        if (d < 3.5) continue;
        const sx = x - cur.x, sy = y - cur.y;
        let lane = 3, open = 5;
        for (const f of foes) {
          const u = clamp(((f.x - cur.x) * sx + (f.y - cur.y) * sy) / (d * d), 0, 1);
          const l = hyp(f.x - cur.x - sx * u, f.y - cur.y - sy * u) - u * d * 0.12;
          lane = Math.min(lane, l);
          open = Math.min(open, hyp(f.x + f.vx * 0.4 - x, f.y + f.vy * 0.4 - y));
        }
        let sc = value(x, y) * 1.1 + lane * 0.8 + open * 0.25
          - Math.abs(d - 8) * 0.12 - hyp(x - me.x, y - me.y) * 0.08;
        const floor = clamp(cur.x - 3, -10, 6);
        if (x < floor) sc -= (floor - x) * 0.2;
        if (x > cur.x + 11) sc -= (x - cur.x - 11) * 0.25;
        if (memory.spot) sc -= hyp(x - memory.spot.x, y - memory.spot.y) * 0.05;
        if (sc > bs) { bs = sc; best = { x, y }; }
      }
    }
    memory.spot = best;
    return { move: moveTo(best.x, best.y), kick: 0 };
  }

  // ---------- cover in defence ----------
  memory.spot = null;
  const bx = ball.x + ball.vx * 0.3, by = clamp(ball.y + ball.vy * 0.3, -10, 10);
  const gdx = bx + 15, gdy = by;
  const gd = hyp(gdx, gdy) || 1;
  let tx, ty;
  if (bx < -4) {
    const r = clamp(gd * 0.45, 1.2, 3.2);
    tx = -15 + gdx / gd * r;
    ty = gdy / gd * r;
  } else {
    tx = -15 + gdx * 0.45;
    ty = gdy * 0.45;
    const other = foes[1];
    tx = tx * 0.7 + Math.min(other.x - 2, bx - 2) * 0.3;
    ty = ty * 0.7 + other.y * 0.8 * 0.3;
  }
  tx = clamp(tx, -14, 9);
  ty = clamp(ty, -8, 8);
  const move = moveTo(tx, ty);
  if (me.wait <= 0 && move !== 0 && me.x > ball.x + 1 && ball.x < -3 && hyp(tx - me.x, ty - me.y) > 3) {
    return quick(move);
  }
  return { move, kick: 0 };
}

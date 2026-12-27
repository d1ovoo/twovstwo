export default function play(s, memory) {
  const me = s.me, mate = s.mate, foes = s.foes, ball = s.ball;
  const DIRS = [[0,0],[1,0],[0.7071,0.7071],[0,1],[-0.7071,0.7071],[-1,0],[-0.7071,-0.7071],[0,-1],[0.7071,-0.7071]];
  const hyp = (x, y) => Math.sqrt(x * x + y * y);
  const dist = (a, b) => hyp(a.x - b.x, a.y - b.y);
  const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
  const unit = (x, y) => { const l = hyp(x, y) || 1; return { x: x / l, y: y / l }; };

  memory.tick = (memory.tick || 0) + 1;

  function segDist(p, a, b) {
    const dx = b.x - a.x, dy = b.y - a.y;
    const k = clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
    return hyp(p.x - a.x - dx * k, p.y - a.y - dy * k);
  }

  // Can player p be at (x,y) after t seconds?
  function gap(p, x, y, t) {
    const e = (1 - Math.exp(-3 * t)) / 3;
    return hyp(x - p.x - p.vx * e, y - p.y - p.vy * e) - 6 * (t - e);
  }

  function intercept(p) {
    let bx = ball.x, by = ball.y;
    for (let t = 0; t <= 3.001; t += 0.05) {
      const k = (1 - Math.exp(-0.6 * t)) / 0.6;
      const x = ball.x + ball.vx * k, y = ball.y + ball.vy * k;
      if (Math.abs(x) > 15 || Math.abs(y) > 10) return { t: t + hyp(bx - p.x, by - p.y) / 12, x: bx, y: by };
      bx = x; by = y;
      if (gap(p, x, y, t) <= 0.75) return { t, x, y };
    }
    return { t: 3 + hyp(bx - p.x, by - p.y) / 6, x: bx, y: by };
  }

  // Steer towards a point, correcting for momentum
  function steer(tx, ty, arrive) {
    const dx = tx - me.x, dy = ty - me.y, d = hyp(dx, dy);
    if (arrive && d < 0.25 && hyp(me.vx, me.vy) < 1.5) return 0;
    const sp = arrive ? Math.min(6, d * 3) : 6;
    const u = unit(dx, dy);
    const wx = u.x * sp + (u.x * sp - me.vx) * 0.8;
    const wy = u.y * sp + (u.y * sp - me.vy) * 0.8;
    if (hyp(wx, wy) < 1.2) return 0;
    const a = Math.round(Math.atan2(wy, wx) / (Math.PI / 4));
    return ((a + 8) % 8) + 1;
  }

  const dBall = dist(me, ball);
  const mateDBall = dist(mate, ball);
  const foeDBall = Math.min(dist(foes[0], ball), dist(foes[1], ball));
  const ballSpeed = hyp(ball.vx, ball.vy);
  const still = p => hyp(p.vx, p.vy) < 0.05;

  const isRestart = p => ballSpeed < 0.05 && still(p) && Math.abs(dist(p, ball) - 0.75) < 0.03 &&
    foes.every(f => dist(f, ball) > 4.5);
  const myRestart = isRestart(me);
  const mateRestart = !myRestart && isRestart(mate);

  if (memory.noTouch && !myRestart) {
    if (mateDBall < 0.95 || foeDBall < 0.95 || (still(ball) && dBall > 1.5 && memory.tick - memory.restartKick > 15)) memory.noTouch = false;
  }

  // Value of our team having the ball at (x,y)
  const V = (x, y) => x * 0.06 + (x > 6 ? 0.6 * Math.max(0, 1 - Math.abs(y) / 7) : 0);

  function evalKick(vx, vy, restart, kickIn) {
    let x = ball.x, y = ball.y;
    for (let t = 0.05; t <= 2.8; t += 0.05) {
      const k = (1 - Math.exp(-0.6 * t)) / 0.6;
      const px = x, py = y;
      x = ball.x + vx * k; y = ball.y + vy * k;
      if (x > 15) {
        const yc = py + (y - py) * (15 - px) / (x - px);
        if (Math.abs(yc) < 2.85) return kickIn ? -0.8 : 12 - t * 2;
        return -0.9;
      }
      if (x < -15) {
        const yc = py + (y - py) * (-15 - px) / (x - px);
        return Math.abs(yc) < 3.3 ? -25 : -2;
      }
      if (Math.abs(y) > 10) return -0.9 - (15 - x) / 60;
      if (t >= 0.1) {
        for (const f of foes) {
          const g = gap(f, x, y, Math.max(0, t - 0.12));
          if (g <= (f.wait < t ? 1.15 : 0.85)) {
            return -0.6 - (15 - x) / 25 - (x < -7 && Math.abs(y) < 5 ? 1 : 0) - (t < 0.3 ? 0.2 : 0);
          }
        }
        if (gap(mate, x, y, Math.max(0, t - 0.1)) <= 0.7) return 1 + V(x, y) - t * 0.15;
        if (!restart && t > 0.55 && gap(me, x, y, t - 0.3) <= 0.6) return 0.8 + V(x, y) - t * 0.15;
      }
    }
    const mt = Math.min(dist(mate, { x, y }), restart ? 99 : dist(me, { x, y }));
    const ft = Math.min(dist(foes[0], { x, y }), dist(foes[1], { x, y }));
    return (mt < ft ? 0.6 + V(x, y) : -0.7 - (15 - x) / 30) - 0.3;
  }

  function bestKick(restart) {
    const u = unit(ball.x - me.x, ball.y - me.y);
    const poke = foes.some(f => { const d = dist(f, ball); return d <= 0.9 && d < dBall; });
    const kickIn = restart && Math.abs(ball.y) > 9.5 && Math.abs(ball.x) < 14.5;
    let best = { val: -1e9, move: 0, kick: 1 };
    for (let m = 0; m < 9; m++) {
      const ax = u.x + 1.5 * DIRS[m][0], ay = u.y + 1.5 * DIRS[m][1];
      if (ax * u.x + ay * u.y <= 0.05) continue;
      const d = unit(ax, ay);
      for (let k = 1; k <= 2; k++) {
        const sp = poke ? 3 : k === 1 ? 13 : 18;
        const val = evalKick(d.x * sp + 0.3 * me.vx, d.y * sp + 0.3 * me.vy, restart, kickIn);
        if (val > best.val) best = { val, move: m, kick: k };
      }
    }
    return best;
  }

  if (myRestart) {
    memory.wait = (memory.wait || 0) + 1;
    const b = bestKick(true);
    if (b.val > 1.4 || (memory.wait > 8 && b.val > 0.5) || memory.wait > 25) {
      memory.noTouch = true;
      memory.restartKick = memory.tick;
      memory.wait = 0;
      return { move: b.move, kick: b.kick };
    }
    return { move: 0, kick: 0 };
  }
  memory.wait = 0;

  const mine = intercept(me), theirs0 = intercept(foes[0]), theirs1 = intercept(foes[1]), ours = intercept(mate);
  const foeT = Math.min(theirs0.t, theirs1.t);

  // Possession
  if (dBall <= 0.92 && !memory.noTouch) {
    const canKick = memory.tick - (memory.lastKick || -99) >= 5 && memory.tick - (memory.burst || -99) >= 5;
    const near = Math.min(dist(foes[0], ball), dist(foes[1], ball));

    // choose dribble direction
    let dm = 1, dv = -1e9;
    for (let m = 1; m < 9; m++) {
      const T = 0.5, e = (1 - Math.exp(-3 * T)) / 3;
      const tx = DIRS[m][0] * 4.2, ty = DIRS[m][1] * 4.2;
      const q = { x: me.x + tx * T + (me.vx - tx) * e + DIRS[m][0] * 0.7, y: me.y + ty * T + (me.vy - ty) * e + DIRS[m][1] * 0.7 };
      let v = V(q.x, q.y) * 2 + q.x * 0.12;
      for (const f of foes) {
        const fp = { x: f.x + f.vx * 0.35, y: f.y + f.vy * 0.35 };
        const d = Math.min(dist(fp, q), segDist(fp, me, q) + 0.3);
        if (d < 3) v -= (3 - d) * (3 - d) * 0.35 * (q.x < -5 ? 1.5 : 1);
      }
      if (Math.abs(q.y) > 9) v -= (Math.abs(q.y) - 9) * 4;
      if (q.x > 14 && Math.abs(q.y) > 2.6) v -= (q.x - 14) * 4;
      if (q.x < -14) v -= (-14 - q.x) * 6;
      if (q.x > 5) {
        for (const gy of [-2.2, 0, 2.2]) {
          const g = { x: 15, y: gy };
          if (foes.every(f => segDist(f, q, g) > 1.3)) v += 0.25;
        }
      }
      if (v > dv) { dv = v; dm = m; }
    }

    if (canKick) {
      const b = bestKick(false);
      let hold;
      if (near > 2.8) hold = 1.2 + V(ball.x + 1.5, ball.y);
      else if (near > 1.7) hold = 0.55 + V(ball.x, ball.y);
      else hold = -0.55 - (15 - ball.x) / 40;
      if (b.val > 5 || b.val > hold + 0.1) {
        memory.lastKick = memory.tick;
        return { move: b.move, kick: b.kick };
      }
    }

    // burst past an opponent
    if (me.wait <= 0 && near < 2.3 && near > 0.9) {
      const d = DIRS[dm];
      const q = { x: ball.x + d[0] * 2, y: ball.y + d[1] * 2 };
      if (d[0] > 0 && Math.abs(q.y) < 9 && q.x < 14.5 && foes.every(f => dist(f, q) > 1.8)) {
        memory.burst = memory.tick;
        return { move: dm, kick: 3 };
      }
    }
    return { move: dm, kick: 0 };
  }

  // Who chases?
  let myT = mine.t, mateT = ours.t;
  if (memory.chaser === true) myT -= 0.12;
  else if (memory.chaser === false) mateT -= 0.12;
  let chaser = myT < mateT || (myT === mateT && (me.x < mate.x || (me.x === mate.x && me.y < mate.y)));
  memory.chaser = chaser;
  if (mateRestart || memory.noTouch) chaser = false;
  else if (mateDBall > 1 && memory.mateNoTouch) chaser = true;

  const ownGoal = { x: -15, y: 0 };

  if (chaser) {
    let tx = mine.x, ty = mine.y;
    const lead = foeT - mine.t;
    if (lead > 0.35) {
      // time to get behind the ball
      const g = unit(15 - mine.x, -mine.y);
      const off = Math.min(0.65, dist(me, mine) * 0.4);
      tx = mine.x - g.x * off; ty = mine.y - g.y * off;
      if (me.x > mine.x + 0.2 && dist(me, mine) < 3 && ballSpeed < 4) {
        ty += me.y >= mine.y ? 0.9 : -0.9;
        tx -= 0.4;
      }
    } else if (foeDBall < 1) {
      const g = unit(ownGoal.x - ball.x, -ball.y);
      tx = ball.x + ball.vx * 0.2 + g.x * 0.4;
      ty = ball.y + ball.vy * 0.2 + g.y * 0.4;
    }
    let move = steer(tx, ty, false);
    let kick = 0;
    if (me.wait <= 0 && dBall > 1.1 && dBall < 3 && Math.abs(lead) < 0.35) {
      const px = ball.x + ball.vx * 0.25, py = ball.y + ball.vy * 0.25;
      const d = hyp(px - me.x, py - me.y);
      if (d > 0.8 && d < 2.3) {
        const a = Math.round(Math.atan2(py - me.y, px - me.x) / (Math.PI / 4));
        move = ((a + 8) % 8) + 1;
        kick = 3;
        memory.burst = memory.tick;
      }
    }
    return { move, kick };
  }

  // Off the ball
  // Emergency: shot heading into our goal
  if (ball.vx < -3 && !memory.noTouch) {
    const k = (-15 - ball.x) / ball.vx;
    if (k < 1 / 0.6 && Math.abs(ball.y + ball.vy * k) < 3.5 && mine.x > -15) {
      return { move: steer(mine.x, mine.y, false), kick: 0 };
    }
  }

  const attacking = mateRestart || (Math.min(ours.t, mateT) + 0.15 < foeT);
  let tx, ty;
  if (attacking) {
    const from = { x: ours.x, y: ours.y };
    let best = -1e9;
    const xs = [from.x - 5, from.x, from.x + 4, from.x + 7, from.x + 10];
    for (const cx of xs) {
      for (const cy of [-7, -4, -1.5, 1.5, 4, 7]) {
        const c = { x: clamp(cx, -12, 12.5), y: cy };
        const sep = dist(c, from);
        let v = V(c.x, c.y) - dist(c, me) * 0.07;
        if (sep < 4) v -= (4 - sep) * 0.5;
        if (sep > 12) v -= (sep - 12) * 0.2;
        for (const f of foes) {
          v += Math.min(1, segDist(f, from, c) / 2.2) * 0.8;
          v += Math.min(4, dist(f, c)) * 0.1;
        }
        // keep some cover when the ball is deep in our half
        if (from.x < -5 && c.x < from.x) v -= 0.5;
        if (v > best) { best = v; tx = c.x; ty = c.y; }
      }
    }
  } else {
    const bx = ball.x + ball.vx * 0.35, by = clamp(ball.y + ball.vy * 0.35, -10, 10);
    const d = hyp(bx + 15, by);
    const r = clamp(d * 0.45, 1.6, 11);
    const u = unit(bx + 15, by);
    tx = -15 + u.x * r;
    ty = u.y * r;
    // mark the free opponent if it is a threat
    const other = dist(foes[0], ball) < dist(foes[1], ball) ? foes[1] : foes[0];
    if (other.x < -3 && d > 5) {
      tx = tx * 0.55 + (other.x - 1.2) * 0.45;
      ty = ty * 0.55 + other.y * 0.8 * 0.45;
    }
    tx = Math.max(tx, -14);
  }

  if (memory.noTouch && hyp(tx - ball.x, ty - ball.y) < 3) tx -= 3;
  if (dBall < 1.6 && (memory.noTouch || attacking)) {
    // stay out of the teammate's way
    tx = me.x + (me.x - ball.x) * 2;
    ty = me.y + (me.y - ball.y) * 2;
  }

  return { move: steer(tx, ty, true), kick: 0 };
}

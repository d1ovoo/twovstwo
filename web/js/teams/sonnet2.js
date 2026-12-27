export default function play(s, memory) {
  const { me, mate, foes, ball } = s;
  const DT = 0.1;
  const DIRS = [[0,0],[1,0],[0.7071,0.7071],[0,1],[-0.7071,0.7071],[-1,0],[-0.7071,-0.7071],[0,-1],[0.7071,-0.7071]];
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const unit = (x, y) => { const l = Math.hypot(x, y) || 1; return [x / l, y / l]; };

  memory.cd = Math.max(0, (memory.cd || 0) - DT);
  memory.noTouch = Math.max(0, (memory.noTouch || 0) - DT);

  const ballAt = (b, t) => {
    const k = (1 - Math.exp(-0.6 * t)) / 0.6;
    return { x: b.x + b.vx * k, y: b.y + b.vy * k };
  };
  // distance still missing for player p to reach point q at time t (<= 0 means reachable)
  const gap = (p, q, t) => {
    const k = (1 - Math.exp(-3 * t)) / 3;
    return Math.hypot(q.x - p.x - p.vx * k, q.y - p.y - p.vy * k) - 6 * (t - k) - 0.75;
  };
  const intercept = (p) => {
    for (let i = 0; i <= 40; i++) {
      const t = i * DT;
      const q = ballAt(ball, t);
      q.x = clamp(q.x, -14.8, 14.8);
      q.y = clamp(q.y, -9.8, 9.8);
      if (gap(p, q, t) <= 0) return { t, q };
    }
    const q = ballAt(ball, 4);
    q.x = clamp(q.x, -14.5, 14.5);
    q.y = clamp(q.y, -9.5, 9.5);
    return { t: 4 + dist(p, q) / 6, q };
  };

  const steer = (tx, ty, arrive) => {
    const dx = tx - me.x, dy = ty - me.y, d = Math.hypot(dx, dy);
    const sp = arrive ? Math.min(6, d * 3) : 6;
    const [ux, uy] = unit(dx, dy);
    const wx = ux * sp + (ux * sp - me.vx) * 1.2;
    const wy = uy * sp + (uy * sp - me.vy) * 1.2;
    if (Math.hypot(wx, wy) < 1.5) return 0;
    let best = 0, bv = -1e9;
    for (let i = 1; i < 9; i++) {
      const v = DIRS[i][0] * wx + DIRS[i][1] * wy;
      if (v > bv) { bv = v; best = i; }
    }
    return best;
  };
  const dirTo = (x, y) => {
    let best = 1, bv = -1e9;
    for (let i = 1; i < 9; i++) {
      const v = DIRS[i][0] * x + DIRS[i][1] * y;
      if (v > bv) { bv = v; best = i; }
    }
    return best;
  };

  const posVal = (x, y) => {
    let v = x / 15;
    if (x > 5) v += (x - 5) / 10 * 0.9 * Math.max(0, 1 - Math.abs(y) / 8);
    if (x < -6) v -= (-6 - x) / 9 * 1.2 * Math.max(0, 1 - Math.abs(y) / 9);
    return v;
  };
  const ourVal = (q) => 0.6 + posVal(q.x, q.y);
  const theirVal = (q) => -0.8 + posVal(q.x, q.y) * 1.3;

  const evalKick = (vx, vy) => {
    const b = { x: ball.x, y: ball.y, vx, vy };
    let tUs = null, qUs = null, tOpp = null, qOpp = null, slack = 9;
    let last = { x: ball.x, y: ball.y };
    for (let i = 1; i <= 35; i++) {
      const t = i * DT;
      const q = ballAt(b, t);
      if (Math.abs(q.x) > 15 || Math.abs(q.y) > 10) {
        if (Math.abs(q.x) > 15) {
          const f = (Math.sign(q.x) * 15 - last.x) / (q.x - last.x);
          const gy = last.y + (q.y - last.y) * f;
          if (q.x > 15 && Math.abs(gy) < 2.8) {
            const p = clamp(0.45 + slack * 0.7, 0.03, 1);
            return p * (9 - t) + (1 - p) * 0.2;
          }
          if (q.x < -15 && Math.abs(gy) < 3.4) return -10;
        }
        if (tUs === null && tOpp === null) return theirVal(last) - 0.15;
        break;
      }
      for (const f of foes) {
        const g = gap(f, q, Math.max(0, t - 0.05));
        if (t > f.wait * 0 ) slack = Math.min(slack, g);
        if (g <= 0 && tOpp === null) { tOpp = t; qOpp = q; }
      }
      if (tUs === null) {
        if (gap(mate, q, Math.max(0, t - 0.1)) <= 0) { tUs = t; qUs = q; }
        else if (t > 0.55 && gap(me, q, t - 0.2) <= 0) { tUs = t + 0.1; qUs = q; }
      }
      if (tUs !== null && tOpp !== null) break;
      last = q;
    }
    const end = { x: clamp(last.x, -15, 15), y: clamp(last.y, -10, 10) };
    const a = tUs === null ? 4 : tUs, o = tOpp === null ? 4 : tOpp;
    const p = clamp(0.5 + (o - a) * 1.6, 0, 1);
    return p * ourVal(qUs || end) + (1 - p) * theirVal(qOpp || end);
  };

  const kickOptions = () => {
    const [ux, uy] = unit(ball.x - me.x, ball.y - me.y);
    let best = { score: -1e9, move: 0, kick: 2 };
    for (let k = 1; k <= 2; k++) {
      for (let m = 0; m < 9; m++) {
        let rx = ux + 1.5 * DIRS[m][0], ry = uy + 1.5 * DIRS[m][1];
        const d = rx * ux + ry * uy;
        if (d < 0) { rx -= d * ux; ry -= d * uy; }
        if (Math.hypot(rx, ry) < 0.05) { rx = ux; ry = uy; }
        const [nx, ny] = unit(rx, ry);
        const sp = k === 1 ? 13 : 18;
        const score = evalKick(nx * sp + 0.3 * me.vx, ny * sp + 0.3 * me.vy);
        if (score > best.score) best = { score, move: m, kick: k };
      }
    }
    return best;
  };

  const still = (p) => Math.hypot(p.vx, p.vy) < 0.05;
  const ballStill = Math.hypot(ball.vx, ball.vy) < 0.05;
  const dBall = dist(me, ball);

  // my restart
  if (ballStill && still(me) && Math.abs(dBall - 0.75) < 0.03) {
    memory.rs = (memory.rs || 0) + 1;
    if (memory.rs >= 4) {
      const best = kickOptions();
      if (best.score > 0.5 || memory.rs >= 28) {
        memory.cd = 0.5;
        memory.noTouch = 1.8;
        return { move: best.move, kick: best.kick };
      }
    }
    return { move: 0, kick: 0 };
  }
  memory.rs = 0;

  const mateRestart = ballStill && still(mate) && Math.abs(dist(mate, ball) - 0.75) < 0.03;

  // release the no-touch lock once somebody else reaches the ball
  if (memory.noTouch > 0 && (dist(mate, ball) < 0.95 || foes.some(f => dist(f, ball) < 0.95))) memory.noTouch = 0;

  const mine = intercept(me), theirs0 = intercept(foes[0]), theirs1 = intercept(foes[1]), ours1 = intercept(mate);
  const oppT = Math.min(theirs0.t, theirs1.t);
  let attacker = mine.t < ours1.t - 0.001 || (Math.abs(mine.t - ours1.t) <= 0.001 && (me.y > mate.y || (me.y === mate.y && me.x > mate.x)));
  if (mateRestart || memory.noTouch > 0) attacker = false;

  const oppNear = Math.min(dist(foes[0], ball), dist(foes[1], ball));

  // on the ball
  if (dBall <= 0.92 && memory.noTouch <= 0 && !mateRestart) {
    const contested = foes.some(f => dist(f, ball) <= 0.9 && dist(f, ball) < dBall);

    // dribble direction
    let bestD = 1, bestS = -1e9;
    for (let i = 1; i < 9; i++) {
      const nx = me.x + DIRS[i][0] * 2.2, ny = me.y + DIRS[i][1] * 2.2;
      let sc = posVal(nx, ny) * 3;
      for (const f of foes) {
        const d = Math.hypot(f.x + f.vx * 0.3 - nx, f.y + f.vy * 0.3 - ny);
        if (d < 3.5) sc -= (3.5 - d) * 0.8;
      }
      if (Math.abs(ny) > 9) sc -= 3;
      if (Math.abs(nx) > 14 && !(nx > 0 && Math.abs(ny) < 2.5)) sc -= 3;
      if (sc > bestS) { bestS = sc; bestD = i; }
    }

    if (memory.cd <= 0) {
      if (contested) {
        const [ux] = unit(ball.x - me.x, ball.y - me.y);
        const m = dirTo(1, -me.y / 10);
        if (ux + 1.5 * DIRS[m][0] > 0.3) {
          memory.cd = 0.5;
          return { move: m, kick: 2 };
        }
      } else {
        const best = kickOptions();
        const near = Math.min(dist(foes[0], me), dist(foes[1], me));
        let keep = ourVal({ x: me.x + DIRS[bestD][0] * 2, y: me.y + DIRS[bestD][1] * 2 });
        keep -= clamp((3.2 - near) * 0.55, 0, 1.4);
        keep += 0.05;
        if (best.score > keep) {
          memory.cd = 0.5;
          return { move: best.move, kick: best.kick };
        }
        if (me.wait <= 0 && near < 1.7) {
          memory.cd = 0.5;
          return { move: bestD, kick: 3 };
        }
      }
    }
    // turn around the ball if it is on the wrong side
    return { move: bestD, kick: 0 };
  }

  if (memory.noTouch > 0 && dBall < 2) {
    return { move: steer(me.x + (me.x - ball.x) * 3, me.y + (me.y - ball.y) * 3, false), kick: 0 };
  }

  if (attacker) {
    const q = mine.q;
    const [gx, gy] = unit(15 - q.x, -q.y);
    const d = dist(me, q);
    const off = clamp((d - 0.8) * 0.3, 0, 0.9);
    let tx = q.x - gx * off, ty = q.y - gy * off;
    // if ahead of the ball, go around it
    if (me.x > q.x + 0.3 && d > 1 && oppT > mine.t + 0.6) {
      tx = q.x - 1.2;
      ty = q.y + (me.y >= q.y ? 0.9 : -0.9);
    }
    const move = steer(tx, ty, false);
    if (me.wait <= 0 && dBall > 1.2 && dBall < 3 && Math.abs(oppT - mine.t) < 0.35) {
      const p = ballAt(ball, 0.25);
      return { move: dirTo(p.x - me.x, p.y - me.y), kick: 3 };
    }
    return { move, kick: 0 };
  }

  // second player
  const weHave = mateRestart || ours1.t < oppT - 0.1 || (dist(mate, ball) < 1 && dist(mate, ball) <= oppNear);
  let tx, ty;

  // danger: ball heading into our goal
  if (ball.vx < -3) {
    const far = ballAt(ball, 3);
    if (far.x < -15) {
      const f = (-15 - ball.x) / (far.x - ball.x);
      if (Math.abs(ball.y + (far.y - ball.y) * f) < 3.6) {
        const q = mine.q;
        if (me.wait <= 0 && dist(me, q) > 1 && mine.t > 0.15 && dBall < 3.5) return { move: dirTo(q.x - me.x, q.y - me.y), kick: 3 };
        return { move: steer(q.x, q.y, false), kick: 0 };
      }
    }
  }

  if (weHave) {
    if (ball.x < 4) {
      tx = ball.x + 6;
      ty = ball.y > 0 ? ball.y - 6 : ball.y + 6;
    } else {
      tx = clamp(ball.x - 3, 3, 11);
      ty = ball.y > 0 ? -2.5 : 2.5;
      if (mateRestart) { tx = 10; ty = ball.y > 0 ? -1.5 : 1.5; }
    }
    // step out of opponents' shadow on the passing lane
    const lx = tx - ball.x, ly = ty - ball.y, L2 = lx * lx + ly * ly || 1;
    for (const f of foes) {
      const u = clamp(((f.x - ball.x) * lx + (f.y - ball.y) * ly) / L2, 0, 1);
      if (Math.hypot(ball.x + lx * u - f.x, ball.y + ly * u - f.y) < 1.5) ty += ty > f.y ? 2 : -2;
    }
    tx = clamp(tx, -12, 13);
    ty = clamp(ty, -8.5, 8.5);
  } else {
    const p = ballAt(ball, 0.4);
    const bx = clamp(p.x, -14.5, 15), by = clamp(p.y, -10, 10);
    const dx = bx + 15, dy = by;
    const d = Math.hypot(dx, dy) || 1;
    const r = clamp(d * 0.45, 1.3, 11);
    tx = -15 + dx / d * r;
    ty = dy / d * r;
  }
  return { move: steer(tx, ty, true), kick: 0 };
}
